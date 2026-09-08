"""
Aegis RAG — Golden-Set Değerlendirme + ABLATION (Aegis vs saf RAG).

Çalışan backend'e gerçek sorular sorar, cevabı altın-set beklentileriyle (expect_any/forbid_any)
kıyaslar; opsiyonel `expected_node_ids` ile routing isabetini ölçer. `--ablation` ile aynı seti
iki kez koşar (tam motor vs `ablation=flat_rag` = ağaç/descent kapalı saf RAG) ve farkı raporlar
— "Aegis vs saf RAG" satış/paper kanıtı.

Önkoşul: backend çalışıyor (port 8002) + belgeler indeksli + tests/golden_set.json dolu.
Kullanım:
    python tests/benchmark_suite.py               # tam motor
    python tests/benchmark_suite.py --ablation     # tam motor vs saf RAG karşılaştırması
    python tests/benchmark_suite.py --chain        # ablation ZİNCİRİ (Faz 6.6, izole katkı tablosu)
"""
import json
import os
import sys
import time
import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.eval import metrics

BACKEND = os.getenv("AEGIS_BACKEND_URL", "http://127.0.0.1:8002")
GOLDEN_PATH = os.path.join(os.path.dirname(__file__), "golden_set.json")
REPORT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "aegis_benchmark_report.md"))
CHAIN_REPORT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "aegis_ablation_chain.md"))


def _norm(s: str) -> str:
    return " ".join((s or "").lower().split())


def run_case(case: dict, ablation: str = None) -> dict:
    payload = {"document_id": case["document_id"], "query": case["query"],
               "model_name": case.get("model_name", "qwen3:8b")}
    if ablation:
        payload["ablation"] = ablation
    t0 = time.perf_counter()
    try:
        r = requests.post(f"{BACKEND}/api/query", json=payload, timeout=180)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        return {"passed": False, "latency": time.perf_counter() - t0, "error": str(e)}

    latency = time.perf_counter() - t0
    raw_answer = data.get("answer", "")
    answer = _norm(raw_answer)
    expect = case.get("expect_any", [])
    forbid = case.get("forbid_any", [])
    hit = any(_norm(e) in answer for e in expect) if expect else True
    bad = any(_norm(f) in answer for f in forbid) if forbid else False

    # Deterministik metrikler (LLM-hakem yok): expect_any = altın cevaplar.
    score = metrics.score_answer(raw_answer, expect) if expect else {"em": 0.0, "f1": 0.0, "contains": 0.0}

    routing = None
    if case.get("expected_node_ids"):
        selected = set(data.get("selected_node_ids", []))
        routing = bool(selected & set(case["expected_node_ids"]))

    return {"passed": hit and not bad, "latency": latency, "routing_hit": routing,
            "score": score, "has_gold": bool(expect),
            "policy": data.get("execution_policy", "-"), "tokens": data.get("context_tokens"),
            "fallback": data.get("fallback_triggered"),
            "descent_ran": bool(data.get("descent_ran", False))}


def _summary(results):
    n = len(results)
    passed = sum(1 for r in results if r.get("passed"))
    routed = [r for r in results if r.get("routing_hit") is not None]
    routing_ok = sum(1 for r in routed if r["routing_hit"])
    lats = [r["latency"] for r in results if r.get("latency") is not None]
    scores = [r["score"] for r in results if r.get("has_gold") and r.get("score")]
    agg = metrics.aggregate(scores)
    ran = sum(1 for r in results if r.get("descent_ran"))
    return {
        "n": n, "passed": passed,
        "pass_rate": (100 * passed / n) if n else 0,
        "routing": f"{routing_ok}/{len(routed)}" if routed else "—",
        "avg_latency": (sum(lats) / len(lats)) if lats else 0,
        "p50": metrics.percentile(lats, 50), "p95": metrics.percentile(lats, 95),
        "em": agg["em"], "f1": agg["f1"], "contains": agg["contains"], "scored": agg["n"],
        "descent_cov": round(100 * ran / n, 1) if n else 0.0,
    }


def _environment():
    """Rapor için ortam bilgisi (parser/LLM/embedder) — /api/health'ten + varsayılanlar."""
    env = {"backend": BACKEND, "llm_provider": "?", "models": []}
    try:
        h = requests.get(f"{BACKEND}/api/health", timeout=5).json()
        env["llm_provider"] = h.get("llm_provider", "?")
        env["models"] = h.get("available_models", [])
    except Exception:
        pass
    return env


# Faz 6.6 ablation zinciri: her kademe bir mekanizma ekler (izole katkı).
CHAIN = [
    ("flat_rag", "Saf RAG (ağaç/descent kapalı)"),
    ("tree_only", "+ ağaç/descent (salt yapısal routing)"),
    ("dual", "+ çift-hat (ısı ipucu + ısı-kapsamı)"),
    ("heat_prop", "+ ısı-ata-yayılımı"),
    ("none", "Tam sistem (+ ÖZET/ABSTRACT kapsamı)"),
]


def run_chain(cases):
    """Ablation zincirini uçtan uca koşar → kademe başına özet (paper'ın katkı tablosu)."""
    rows = []
    for mode, label in CHAIN:
        results = [run_case(c, ablation=(None if mode == "none" else mode)) for c in cases]
        s = _summary(results)
        rows.append((mode, label, s))
        print(f"  [zincir] {mode:10s} pass %{s['pass_rate']:.0f} | EM %{s['em']:.1f} | "
              f"F1 %{s['f1']:.1f} | descent %{s['descent_cov']:.0f} | {s['avg_latency']:.1f}s")
    return rows


def main():
    ablation = "--ablation" in sys.argv
    chain = "--chain" in sys.argv
    if not os.path.exists(GOLDEN_PATH):
        print(f"[!] {GOLDEN_PATH} yok."); return
    cases = json.load(open(GOLDEN_PATH, encoding="utf-8"))
    if not cases:
        print("[!] golden_set.json boş."); return

    if chain:
        print(f"[Aegis Ablation Zinciri] {len(cases)} soru x {len(CHAIN)} kademe, backend={BACKEND}\n")
        rows = run_chain(cases)
        env = _environment()
        out = ["# Aegis RAG — Ablation Zinciri (izole katkı)", "",
               f"- **Backend:** {env['backend']}  |  **LLM sağlayıcı:** {env['llm_provider']}",
               f"- **Modeller:** {', '.join(env['models']) or '—'}  |  **Soru:** {len(cases)}", "",
               "| Kademe | Mekanizma | Pass% | EM% | F1% | Δ F1 | Descent% | Ort. gecikme | p95 |",
               "|---|---|---|---|---|---|---|---|---|"]
        prev_f1 = None
        for mode, label, s in rows:
            delta = "—" if prev_f1 is None else f"{s['f1'] - prev_f1:+.1f}"
            out.append(f"| `{mode}` | {label} | %{s['pass_rate']:.0f} | %{s['em']:.1f} | "
                       f"%{s['f1']:.1f} | {delta} | %{s['descent_cov']:.0f} | {s['avg_latency']:.1f}s | {s['p95']:.1f}s |")
            prev_f1 = s["f1"]
        out += ["", "> **Descent%** = descent'in gerçekten koştuğu sorgu oranı. `flat_rag`'da tanım gereği 0; "
                "diğer kademelerde %100 değilse ağaç mekanizması ölçülmemiştir → AEGIS_DESCENT_MIN_NODES=0 ile yeniden koş.",
                "> **Δ F1** = bir önceki kademeye göre izole katkı.",
                "> RAM ölçümü buraya dahil değildir: bellek ağırlıklı olarak model sunucusunda "
                "(Ollama/vLLM) tutulur; kademeler arasında değişmez. Model-boyutu/RAM eğrisi için "
                "ölçekleme deneyine (Faz 6.5) bakınız."]
        open(CHAIN_REPORT_PATH, "w", encoding="utf-8").write("\n".join(out))
        print(f"\n[Rapor] {os.path.basename(CHAIN_REPORT_PATH)}")
        return

    print(f"[Aegis Golden-Set] {len(cases)} soru, backend={BACKEND}, ablation={ablation}\n")
    full, flat = [], []
    for i, c in enumerate(cases, 1):
        r_full = run_case(c, ablation=None)
        full.append(r_full)
        line = f"  [{i}/{len(cases)}] tam={'OK ' if r_full.get('passed') else 'FAIL'}"
        if ablation:
            r_flat = run_case(c, ablation="flat_rag")
            flat.append(r_flat)
            line += f" | saf_rag={'OK ' if r_flat.get('passed') else 'FAIL'}"
        print(line + f"  {c['query'][:55]}")

    sf = _summary(full)
    env = _environment()
    out = ["# Aegis RAG — Golden-Set Değerlendirme Raporu", ""]
    out += ["## Ortam", "",
            f"- **Backend:** {env['backend']}  |  **LLM sağlayıcı:** {env['llm_provider']}",
            f"- **Modeller:** {', '.join(env['models']) or '—'}", ""]
    out.append(f"- **Soru:** {sf['n']}  |  **Geçen (expect/forbid):** {sf['passed']}/{sf['n']} (%{sf['pass_rate']:.0f})")
    out.append(f"- **Routing isabeti:** {sf['routing']}  |  **Descent kapsama:** %{sf['descent_cov']:.0f} "
               f"(descent'in gerçekten koştuğu sorgu oranı; <%100 ise AEGIS_DESCENT_MIN_NODES=0 ile koş)")
    out += ["", "## Deterministik Metrikler (LLM-hakem yok; {} altın-cevaplı soru)".format(sf["scored"]), "",
            "| Metrik | Değer |", "|---|---|",
            f"| Exact Match (EM) | %{sf['em']:.1f} |",
            f"| Token-F1 | %{sf['f1']:.1f} |",
            f"| Substring (contains) | %{sf['contains']:.1f} |",
            "", "## Gecikme", "",
            f"- **Ort.:** {sf['avg_latency']:.1f}s  |  **p50:** {sf['p50']:.1f}s  |  **p95:** {sf['p95']:.1f}s"]
    if ablation:
        sr = _summary(flat)
        out += ["", "## Ablation: Tam Motor vs Saf RAG", "",
                "| Mod | Geçen | Pass% | EM% | F1% | Descent% | Ort. gecikme |", "|---|---|---|---|---|---|---|",
                f"| **Aegis (tam motor)** | {sf['passed']}/{sf['n']} | %{sf['pass_rate']:.0f} | %{sf['em']:.1f} | %{sf['f1']:.1f} | %{sf['descent_cov']:.0f} | {sf['avg_latency']:.1f}s |",
                f"| Saf RAG (ağaç/descent kapalı) | {sr['passed']}/{sr['n']} | %{sr['pass_rate']:.0f} | %{sr['em']:.1f} | %{sr['f1']:.1f} | %{sr['descent_cov']:.0f} | {sr['avg_latency']:.1f}s |",
                "", f"> **Fark:** Aegis, saf RAG'a göre **+{sf['pass_rate'] - sr['pass_rate']:.0f} puan** pass, **+{sf['f1'] - sr['f1']:.1f} puan** F1."]
    open(REPORT_PATH, "w", encoding="utf-8").write("\n".join(out))
    print(f"\n[Rapor] aegis_benchmark_report.md")
    print(f"[Metrik] Pass %{sf['pass_rate']:.0f} | EM %{sf['em']:.1f} | F1 %{sf['f1']:.1f} | p95 {sf['p95']:.1f}s")
    if ablation:
        print(f"[Ablation] Aegis F1 %{sf['f1']:.1f} vs saf RAG F1 %{_summary(flat)['f1']:.1f}")


if __name__ == "__main__":
    main()
