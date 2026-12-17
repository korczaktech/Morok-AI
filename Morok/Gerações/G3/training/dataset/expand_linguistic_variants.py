#!/usr/bin/env python3
"""Generate 30–50 semantic paraphrases per sentence through an OpenAI-compatible API."""
from __future__ import annotations
import argparse, csv, difflib, hashlib, json, os, re, sys, time, unicodedata
import urllib.error, urllib.request
from pathlib import Path

DEFAULT_COUNT, MIN_COUNT, MAX_COUNT = 40, 30, 50
STYLE_DISTRIBUTION = ("12 naturais/conversacionais; 8 coloquiais leves; 6 simples e diretas; "
                      "4 formais claras; 4 com sintaxe diferente; 3 concisas; 3 explicativas sem fatos novos.")

def normalize(text: str) -> str:
    value = unicodedata.normalize("NFC", text).casefold().strip()
    return re.sub(r"[\W_]+", "", re.sub(r"\s+", " ", value), flags=re.UNICODE)

def digest(text: str) -> str:
    return hashlib.sha256(unicodedata.normalize("NFC", text).encode("utf-8")).hexdigest()

def near_duplicate(candidate: str, previous: list[str], threshold: float = 0.98) -> bool:
    return any(difflib.SequenceMatcher(None, candidate, item, autojunk=False).ratio() >= threshold
               for item in previous)

def read_sources(path: Path) -> list[str]:
    raw = path.read_bytes().decode("utf-8", errors="strict")
    result, seen = [], set()
    for line_number, line in enumerate(raw.splitlines(), 1):
        if any(ord(ch) < 32 and ch != "\t" for ch in line):
            raise ValueError(f"caractere de controle na linha {line_number}")
        # Mirror the C++ denoising sentence boundaries: . ! ? and ellipsis.
        for match in re.finditer(r"[^.!?…]+[.!?…]?", line):
            text = unicodedata.normalize("NFC", match.group(0)).strip()
            if not text:
                continue
            key = normalize(text)
            if key and key not in seen:
                seen.add(key)
                result.append(text)
    if not result:
        raise ValueError("corpus de entrada vazio")
    return result

def prompt_for(sentence: str, count: int) -> str:
    return f"""Você é especialista em português brasileiro contemporâneo. Gere exatamente {count} paráfrases semanticamente equivalentes.
FRASE ORIGINAL: {json.dumps(sentence, ensure_ascii=False)}
Distribuição: {STYLE_DISTRIBUTION}
Regras:
- Preserve significado, fatos, polaridade, modalidade, tempo verbal, quantidades, nomes e relações.
- Preserve o ato comunicativo: não transforme afirmação em pergunta, ordem em afirmação ou hipótese em certeza.
- Não acrescente contexto, causas, exemplos ou informações novas.
- Use português brasileiro natural; gírias leves e amplamente compreensíveis.
- Evite regionalismos raros, arcaísmos, rebuscamento e linguagem artificial.
- Mude a construção, não apenas palavras isoladas. Cada frase deve ser autônoma e gramatical.
- Não inclua a frase original nem duplicatas, inclusive diferenças só de caixa, acento ou pontuação.
- Preserve ambiguidades da origem. Não declare que as paráfrases foram validadas.
Responda somente JSON: {{"variations":[{{"text":"...","style":"conversacional"}}]}}
O array deve conter exatamente {count} objetos. style é um rótulo curto em português."""

def generate(sentence: str, count: int, base_url: str, key: str, model: str,
             timeout: int, retries: int) -> list[dict[str, str]]:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps({"model": model, "temperature": 0.75,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "Gere paráfrases fiéis e siga o JSON solicitado."},
                {"role": "user", "content": prompt_for(sentence, count)}]},
            ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST")
    last_error = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            body = json.loads(data["choices"][0]["message"]["content"])
            items = body.get("variations") if isinstance(body, dict) else body
            if not isinstance(items, list) or len(items) != count:
                raise ValueError(f"API retornou quantidade diferente de {count}")
            seen, result = [normalize(sentence)], []
            for index, item in enumerate(items, 1):
                if isinstance(item, str):
                    text, style = item, "não especificado"
                elif isinstance(item, dict):
                    text, style = item.get("text"), item.get("style", "não especificado")
                else:
                    raise ValueError(f"variação {index} tem tipo inválido")
                if not isinstance(text, str) or not isinstance(style, str):
                    raise ValueError(f"campos inválidos na variação {index}")
                text = unicodedata.normalize("NFC", text).strip()
                key_text = normalize(text)
                if len(text) < 3 or not key_text or key_text in seen or near_duplicate(key_text, seen):
                    raise ValueError(f"variação {index} vazia, duplicada ou quase idêntica")
                seen.append(key_text)
                result.append({"text": text, "style": style.strip()[:48] or "não especificado"})
            return result
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
                KeyError, IndexError, TypeError, ValueError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"falha após {retries + 1} tentativas: {last_error}")

def read_existing(path: Path, count: int) -> dict:
    result = {}
    if not path.exists():
        return result
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        sid = record.get("source_id")
        if not sid or sid in result or len(record.get("variants", [])) != count:
            raise ValueError(f"manifesto inválido ou duplicado na linha {line_no}")
        result[sid] = record
    return result

def update_review_tsv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            required = {"source_id", "variant_id", "decision", "text"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError("cabeçalho inválido na planilha de revisão")
            existing = {(row["source_id"], row["variant_id"]) for row in reader}
    mode = "a" if path.exists() else "w"
    with path.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        if mode == "w":
            writer.writerow(["source_id", "variant_id", "decision", "text"])
        for record in records:
            for item in record["variants"]:
                key = (record["source_id"], item["variant_id"])
                if key not in existing:
                    writer.writerow([*key, "TODO", item["text"]])
                    existing.add(key)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--base-url", default=os.getenv("MOROK_LLM_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--model", default=os.getenv("MOROK_LLM_MODEL", ""))
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--review-tsv", type=Path)
    args = parser.parse_args()
    if not MIN_COUNT <= args.count <= MAX_COUNT:
        parser.error("--count deve estar entre 30 e 50")
    if args.limit < 0 or args.timeout < 1 or args.retries < 0:
        parser.error("limite, timeout ou retries inválido")
    key = os.getenv("MOROK_LLM_API_KEY", "").strip()
    if not key:
        parser.error("defina MOROK_LLM_API_KEY; não grave a chave no repositório")
    if not args.model.strip():
        parser.error("defina MOROK_LLM_MODEL ou informe --model")
    if args.input.resolve() == args.output.resolve():
        parser.error("a saída não pode sobrescrever o corpus original")
    sentences = read_sources(args.input)
    if args.limit:
        sentences = sentences[:args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing = read_existing(args.output, args.count)
    records, processed = list(existing.values()), 0
    review = args.review_tsv or args.output.with_suffix(".review.tsv")
    update_review_tsv(review, records)
    with args.output.open("a", encoding="utf-8", newline="\n") as handle:
        for number, sentence in enumerate(sentences, 1):
            sid, sha = digest(sentence)[:20], digest(sentence)
            if sid in existing:
                old = existing[sid]
                if old.get("source_sha256") != sha or old.get("source_text") != sentence:
                    raise ValueError(f"frase {sid} mudou desde a geração anterior")
                continue
            print(f"[{number}/{len(sentences)}] Gerando {args.count} para {sid}", flush=True)
            variants = generate(sentence, args.count, args.base_url, key, args.model,
                                args.timeout, args.retries)
            record = {"source_id": sid, "source_sha256": sha, "source_text": sentence,
                "language": "pt-BR", "generator_model": args.model,
                "requested_variants": args.count, "review_status": "pending-human-review",
                "variants": [
                    {"variant_id": f"{sid}-{i:02d}", **item, "review_status": "pending-human-review"}
                    for i, item in enumerate(variants, 1)]}
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            existing[sid] = record
            records.append(record)
            processed += 1
            update_review_tsv(review, records)
    update_review_tsv(review, records)
    print(f"Frases: {len(sentences)}; novas nesta execução: {processed}")
    print(f"Manifesto: {args.output}\nRevisão: {review}")
    print("PENDENTE: nenhuma paráfrase foi aprovada automaticamente.")
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        raise SystemExit(1)
