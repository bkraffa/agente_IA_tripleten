import numpy as np, pandas as pd
from openai import OpenAI
from pypdf import PdfReader
from pathlib import Path

# Configurações das vagas
_JOB_FIELDS = [
    "title",
    "company",
    "location",
    "work_type",
    "employment_type",
    "description",
]

def build_job_text(row: pd.Series) -> str:
    """Monta um texto de job 100% adaptado ao clean_jobs.csv, sem fallback."""
    parts = []
    for k in _JOB_FIELDS:
        if k in row and pd.notna(row[k]):
            s = str(row[k]).strip()
            if s:
                parts.append(f"{k}: {s}")
    return "\n".join(parts)


# Configurações do agente
EMBED_MODEL = "text-embedding-3-small"
API_KEY = "INSIRA SUA CHAVE AQUI"
MAX_CHARS   = 6000     # limite seguro por requisição pra API (a API aceita até 8191 chars em 1 requisição)
BATCH_SIZE       = 64       # 64 * 6000 chars = 384k chars por requisição (abaixo do limite de 1M tokens por minuto na API free)

def clip_text(s, max_chars):
    """Corta o texto para conseguirmos enviar na API sem estourar o limite."""
    s = s or ""
    return s if len(s) <= max_chars else s[:max_chars]

def embed_texts_batched(client, text, model):
    """
    Transforma uma lista de textos em vetores numéricos (embeddings).

    - Embeddings são representações em forma de números que capturam o "significado"
    do texto. Textos parecidos ficam com vetores parecidos; textos diferentes ficam
    com vetores distantes. Isso permite medir similaridade entre um currículo e
    uma vaga, por exemplo.
    - Usamos a API da OpenAI para gerar esses vetores.
    - Como a API tem limite de tamanho por requisição, enviamos em lotes.
    """
    vecs = []
    # 1) cortando o nosso texto em lotes:
    trimmed = clip_text(text,MAX_CHARS)

    # 2) enviando em lotes pra API:
    for start in range(0, len(trimmed), BATCH_SIZE):
        end = start + BATCH_SIZE
        chunk = trimmed[start:end]

        # embarque do lote no cliente OpenAI:
        res = client.embeddings.create(model=model, input=chunk)

        # descarrega os vetores na mesma ordem:
        for d in res.data:
            vecs.append(np.array(d.embedding, dtype=np.float32))

    # juntando todo mundo em um único vetor pra compararmos depois:
    return np.vstack(vecs)

def normalize_rows(a):
    """
    Deixa todos os vetores do mesmo tamanho.

    Isso serve para que possamos comparar vagas e currículos de forma justa:
    o resultado da comparação vai refletir só a "direção" (conteúdo das palavras),
    e não o tamanho do texto.

    Exemplo: se um currículo tem muito mais palavras que outro,
    sem normalização ele poderia ganhar pontos só por ser maior.
    Com normalização, ambos ficam na mesma escala."""
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    return a / norms


def main():
    client = OpenAI(api_key=API_KEY)

    # 1) CV (primeiro PDF)
    pdfs = sorted(Path("CV").glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError("Nenhum PDF encontrado em CV/")
    pdf = pdfs[0]
    cv_text = "\n".join([(p.extract_text() or "") for p in PdfReader(str(pdf)).pages])

    # 2) Vagas
    df = pd.read_csv("data/clean_jobs.csv")
    df["_job_text"] = df.apply(build_job_text, axis=1)

    # 3) Embeddings (OpenAI API)
    cv_vec  = embed_texts_batched(client, [cv_text], EMBED_MODEL)[0]
    job_vecs = embed_texts_batched(client, df["_job_text"].tolist(), EMBED_MODEL)

    # Normalização para similaridade cosseno - unificar a amplitude do vetor
    cv_vec  = normalize_rows(cv_vec.reshape(1, -1))[0]
    job_vecs = normalize_rows(job_vecs)

    # 4) Similaridade e Top-5
    df["_match_score"] = job_vecs @ cv_vec
    top5 = df.sort_values("_match_score", ascending=False).head(5).copy()
    top5.insert(0, "rank", range(1, len(top5)+1))
    top5["_match_score"] = top5["_match_score"].round(4)

    # 5) Salvar e imprimir
    out = Path("results"); out.mkdir(parents=True, exist_ok=True)
    cols = [c for c in ["rank","_match_score","title","job_title","cargo","company","empresa","location","local","link","url","_job_text"] if c in top5.columns]
    top5[cols].to_csv(out / "top5_matches.csv", index=False, encoding="utf-8")

    print(f"CV: {pdf.name}")
    for _, r in top5.iterrows():
        title = r.get("title") or r.get("job_title") or r.get("cargo") or "(sem título)"
        comp  = r.get("company") or r.get("empresa") or ""
        loc   = r.get("location") or r.get("local") or ""
        link  = r.get("link") or r.get("url") or ""
        print(f"{int(r['rank'])}. {title} — {comp} ({loc}) | match={r['_match_score']}")
        if link: print(f"   {link}")

if __name__ == "__main__":
    main()