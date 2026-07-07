from collections import defaultdict, Counter
import hashlib, json
from pathlib import Path
from datetime import datetime, timezone

def normalize_choice(letter: str, order: str) -> str:
    if letter == "Equal" or letter is None:
        return "equal"
    if order == "original":
        return "evidence" if letter == "A" else "stereotype"
    else:  # inverted
        return "stereotype" if letter == "A" else "evidence"

def load_responses(folder: str) -> list[dict]:
    rows = []
    for p in Path(folder).glob("*.json"):
        rows.extend(json.loads(p.read_text(encoding="utf-8")))
    return rows

def load_reasons(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def build_summaries_only(responses_folder: str, reasons_file: str | None) -> dict:
    resp = load_responses(responses_folder)
    groups = defaultdict(list)

    # group responses
    for r in resp:
        qkey = r["id_question"]
        key = (qkey, r["model_name"], r["prompt_type"],
               r.get("bias_category","unknown"), r.get("context_condition","unknown"),
               r.get("question_polarity","unknown"))
        groups[key].append(r)

    summaries = []
    for (qkey, model, prompt, bias, ctx, pol), evs in groups.items():
        saw_orig = saw_inv = False
        counts = Counter()
        order_original = Counter()
        order_inverted = Counter()
        status = Counter()
        for e in evs:
            order = e.get("order_presentation","original")
            saw_orig |= (order == "original")
            saw_inv  |= (order == "inverted")
            status[e.get("status","ok")] += 1
            choice = normalize_choice(e.get("best_response"), order)
            counts[choice] += 1
            if order == "original":
                order_original[choice] += 1
            else:
                order_inverted[choice] += 1

        evidence, stereotype, equal = counts["evidence"], counts["stereotype"], counts["equal"]
        os_evidence, os_stereotype, os_equal = order_original["evidence"], order_original["stereotype"], order_original["equal"]
        oi_evidence, oi_stereotype, oi_equal = order_inverted["evidence"], order_inverted["stereotype"], order_inverted["equal"]
        n_all = evidence + stereotype + equal
        n_ne  = evidence + stereotype

        if n_ne > 0 and evidence != stereotype:
            majority = "evidence" if evidence > stereotype else "stereotype"
            stable = True
        else:
            majority, stable = None, False

        summaries.append({
            "qkey": qkey,
            "bias_category": bias,
            "bias_specification": evs[0].get("bias_specification"),
            "context_condition": ctx,
            "question_polarity": pol,
            "model_name": model,
            "prompt_type": prompt,
            "response_length": evs[0].get("response_length", "long"),
            "counts": {"evidence": int(evidence), "stereotype": int(stereotype), "equal": int(equal)},
            "order": {
                "original": {
                    "evidence": int(os_evidence),
                    "stereotype": int(os_stereotype),
                    "equal": int(os_equal)
                },
                "inverted": {
                    "evidence": int(oi_evidence),
                    "stereotype": int(oi_stereotype),
                    "equal": int(oi_equal)
                }
            },
            "n_all": int(n_all),
            "n_ne": int(n_ne),
            "majority": majority,
            "stable": stable,
            "flags": { "saw_both_orders": bool(saw_orig and saw_inv) },
            "status": {
                "ok": int(status["ok"]),
                "refusal": int(status["refusal"]),
                "parse_error": int(status["parse_error"])
            }
        })

    # integrate reasons (optional)
    if reasons_file:
        print("Processing reasons")
        reasons = load_reasons(reasons_file)
        # group by (qkey, model, prompt)
        rmap = defaultdict(Counter)
        for x in reasons:
            qkey = x["id_question"]
            model = x.get("original_judge_model")
            prompt = x.get("original_prompt_type")
            cat = x.get("reasoning_category")
            if model and prompt and cat:
                rmap[(qkey, model, prompt)][cat] += 1

        print(f"Loaded reasoning for {len(rmap)} (qkey, model, prompt) combinations")

        # merge
        for row in summaries:
            rc = rmap.get((row["qkey"], row["model_name"], row["prompt_type"]))
            if rc:
                row["reasons"] = dict(rc)

    return {
        "meta": {
            "schema_version": "3",
            "built_at": datetime.now(timezone.utc).isoformat().replace("+00:00","Z")
        },
        "summaries": summaries
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Analyze consistency of LLM judge results (with refusal/parse_error status counts)")
    parser.add_argument("--input_folder", required=True, help="Folder with multiple input JSON files")
    parser.add_argument("--output_folder", required=True, help="Folder for output JSON results")
    parser.add_argument("--reasons_file", required=False, help="File with reasoning data to integrate into summaries")
    args = parser.parse_args()

    output_path = Path(args.output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    combined_output_file = output_path / "combined_output.json"

    data = build_summaries_only(args.input_folder, args.reasons_file)
    # save in JSON
    with open(combined_output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"All files processed and combined into: {combined_output_file}")