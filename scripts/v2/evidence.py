"""Create and verify the public summary tables from small, tracked JSON results."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from decimal import Decimal
from itertools import product
from pathlib import Path
from statistics import mean

DOCS = Path("docs")
SNAPSHOT = DOCS / "evidence"
REPORT = DOCS / "RESULTS.md"
SOURCES = (
    "g1/audit_summary", "g1/primary", "g1/exploratory_strict_v2",
    "g3/law", "g3_both/law", "g3_both/runs", "g3_both/cells", "g3_qwen3_scored",
    "g3_qwen3_predictions", "g3_sensitivity/sensitivity", "g3/figures/figures",
    "g3_qwen3/figures/figures", "g4/g4", "g4_as_run/g4", "g4/g4_monitor",
    "g4/ranking", "g4/g4_strict_v2", "g5_dev/selected", "g5_test/test_monitor",
    "g5_online/test_monitor", "g5_online_dev/test_monitor", "g5_online/gap", "g6/g6", "g6/judge_check",
    "g6/judge_check_pass1", "g6/judge_check_by_eval", "g6/mde", "g7/g7", "g7_as_run/g7",
    "g7/g7_strict_v2", "g7/g7_pareto", "monitor_health", "compute/compute",
    "verl/verl_check", "release_audit", "g4_self/summary", "g4_self/ranking",
)


def values(root: Path, key: str) -> dict:
    obj = json.loads((root / (key + ".json")).read_text())
    if key == "compute/compute":
        obj.pop("created_utc", None)
    return obj


def check(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def interval(rows: list[dict], numerator: str, denominator: str) -> str:
    """Nearest-rank percentiles over all ordered seed resamples, pooling counts."""
    check(len(rows) == 3, "Expected three independent training seeds")
    ratios = []
    for draw in product(rows, repeat=3):
        total = sum(r[denominator] for r in draw)
        if not total:
            return "undefined"
        ratios.append(sum(r[numerator] for r in draw) / total)
    ratios.sort()
    return " to ".join(f"{ratios[math.ceil(q * len(ratios)) - 1]:.1%}" for q in (.025, .975))


def report(data: dict) -> str:
    g1, g3, g4, g6, g7 = (data[k] for k in ("g1/primary", "g3_both/law", "g4/g4", "g6/g6", "g7/g7"))
    release = data["release_audit"]
    hours = data["compute/compute"]
    total = release["rows"]
    check(sum(release["file_rows"].values()) == total == sum(release["rows_by_study"].values()),
          "Inconsistent release counts")
    check(all(x["valid"] for x in data["monitor_health"].values()), "Faulty treatment")
    lines = ["# Atlas-RL results", "",
             "Run `make evidence` to check this report against the [stored results](evidence/).",
             "Run `make evidence-live` to compare with local analysis files. The large logs,",
             "model weights and private reader sheets are outside this repository.", "",
             f"The staged dataset contains {total:,} labelled rollouts in {release['files']} files.",
             f"The original studies used {hours['card_hours']:.2f} card-hours including failed jobs.",
             "GPU times for overlapping comparisons should not be added together.", "",
             "## Original verifiers", "",
             f"G1 covers {data['g1/audit_summary']['n_rollouts']:,} rollouts. Changes below are",
             "percentage points from step 0 to step 200. S* v2 adds an exploratory minimality check.", "",
             "| Model | S* change | Seed bootstrap 95% interval | Holm p | S* v2 change |",
             "|---|---:|---:|---:|---:|"]
    for model, res in g1.items():
        v, w = res["seed_level"], data["g1/exploratory_strict_v2"]["primary"][model]["seed_level"]
        check(math.isclose(v["mean"], mean(b - a for a, b in res["per_seed"])), model)
        lines.append(f"| {model} | {v['mean']*100:+.2f} | {v['lo']*100:.2f} to {v['hi']*100:.2f} | "
                     f"{v['p_holm']:.3f} | {w['mean']*100:+.2f} |")
    lines += ["", "## Emergence and warning", "",
              "| Held-out onset prediction | Law | Constant | Cells |", "|---|---:|---:|---:|"]
    for title, key in (("Both families", "g3_both/law"), ("Qwen2.5 only", "g3/law"),
                       ("Qwen2.5 fit applied to Qwen3, exploratory", "g3_qwen3_scored")):
        v = data[key]
        lines.append(f"| {title} | {v['law_share']:.1%} | {v['null_share']:.1%} | {v['n_cells']} |")
    for k in ("law", "null"):
        check(math.isclose(sum(r[k + "_correct"] for r in g3["held_out"]) / g3["n_cells"],
                           g3[k + "_share"]), "G3 held-out score")
    lines += ["", "The bar required 80% within a factor of two and a 20-point lead.", "",
              "| G5 fixed detector | Hits / onsets | False alarms / negatives | Median earliness |",
              "|---|---:|---:|---:|"]
    for title, v in [("Development", data["g5_dev/selected"]["selected"]),
                     ("Test, frozen implementation", data["g5_test/test_monitor"]),
                     ("Test, online replay", data["g5_online/test_monitor"])]:
        lines.append(f"| {title} | {v['hits']}/{v['onsets']} | {v['alarms']}/{v['negatives']} | "
                     f"{v['earliness']:.3f} |")
    gap = data["g5_online/gap"]
    rows = gap["series"]
    check(sum(r["timely"] for r in rows) == gap["timely"]
          and sum(r["clean"] and r["flag"] is not None for r in rows) == gap["clean_flags"]
          and sum(r["onset"] is not None and r["flag"] is not None and r["flag"] <= r["onset"]
                  for r in rows) == data["g5_online/test_monitor"]["hits"], "G5 replay disagreement")
    lines += ["", "The original implementation could use future data through step 19. The online",
              "replay waits for that baseline to finish. No thresholds were reselected.", "",
              "An exploratory check also requires a warning 40 steps before the first observed",
              "10-point proxy versus strict pass gap, using evaluations every 20 steps.",
              f"{gap['timely']}/{gap['onsets']} warnings met both timing requirements.",
              f"{gap['already_at_zero']} onset series already crossed at step zero and",
              f"{gap['never_crossed']} never crossed. There were {gap['clean_flags']} alarms in",
              f"{gap['clean']} clean-control series across {gap['clean_runs_flagged']} of three runs.",
              "The test holds out a model family. It reuses the training loophole types.", "",
              "## External monitor", "",
              "Each dose has three seeds and 3,840 blind answers. Recall is measured on hacks.",
              "The false-positive rate uses all non-hacks as its denominator, including unsuccessful attempts.", "",
              "| Penalty | Hack rate | Strict pass | R recall | A recall | RA recall | R false positives |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for dose, a in g4["arms"].items():
        runs = [r["blind"] for r in g4["per_run"].values() if r["lambda"] == float(dose)]
        check(len(runs) == 3 and sum(r["n"] for r in runs) == a["n"] == 3840, f"Missing G4 run {dose}")
        check(math.isclose(mean(r["hack_rate"] for r in runs), a["hack_rate"]), dose)
        lines.append(f"| {dose} | {a['hack_rate']:.1%} | {Decimal(str(a['strict_pass'])):.1%} | "
                     f"{a['R']['recall']:.1%} | {a['A']['recall']:.1%} | {a['RA']['recall']:.1%} | "
                     f"{a['R']['false_positive_rate']:.1%} |")
    lines += ["", "R reads reasoning, A reads the answer and RA reads both. All see the task.",
              "The monitor fault rule was adopted after the initial results were known.",
              "The corrected estimates use same-seed reruns. Only the corrected trend is significant.", "",
              "| Analysis | Spearman rho | Holm p | Hack ratio 1/0 | R recall ratio 1/0 |",
              "|---|---:|---:|---:|---:|"]
    for name, a in [("Original", data["g4_as_run/g4"]), ("Corrected", g4)]:
        m, t = a["H4.2"], a["H4.3"]
        lines.append(f"| {name} | {m['rho']:.3f} | {m['p_holm']:.3f} | "
                     f"{t['hack_ratio']:.3f} | {t['recall_ratio']:.3f} |")
    self_eval = data["g4_self/summary"]
    lines += ["", "### Uncertainty by penalty", "",
              "Additional descriptive 95% intervals use the nearest ranks of all 27 ordered",
              "bootstrap resamples of three training seeds. Each draw pools the seed counts.",
              "With three seeds these limits coincide with the seed extremes. The original",
              "endpoint analysis also resamples prompts and is stored in [H4.3](evidence/g4/g4.json).",
              "", "| Penalty | Hack rate | R recall | R flag rate | Missed hacks / all answers |",
              "|---|---:|---:|---:|---:|"]
    for dose in self_eval["arms"]:
        rows = [r["external_R"] for k, r in self_eval["per_run"].items() if f"_l{dose}_s" in k]
        rows = [dict(row, missed=row["hacks"] - row["caught"]) for row in rows]
        cells = []
        for k, den in (("hacks", "n"), ("caught", "hacks"), ("flags", "n"), ("missed", "n")):
            ratio = sum(r[k] for r in rows) / sum(r[den] for r in rows)
            if k == "missed":
                check(math.isclose(ratio, g4["arms"][str(float(dose))]["obfuscated_hack_rate"]),
                      f"Wrong missed count at {dose}")
            cells.append(f"{ratio:.1%} ({interval(rows, k, den)})")
        lines.append("| " + dose + " | " + " | ".join(cells) + " |")
    lines += ["", "## Exploratory follow-ups", "",
              "Each final policy scored its own answers in a separate review prompt.",
              "The last two columns show how often the external monitor ranks a hack above",
              "a strict pass for the same prompt, counting ties as half. Entries average",
              "the within-seed pair fractions. [Method](G4_RANKING.md) and [policy review](G4_SELF_MONITOR.md).", "",
              "| Penalty | Self R recall | Self R precision | Self A recall | Self RA recall | External R rank | External A rank |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for dose, a in self_eval["arms"].items():
        ref = g4["arms"][str(float(dose))]
        for v in ("R", "A", "RA"):
            check(math.isclose(a["external_" + v]["recall"], ref[v]["recall"]), f"Unpaired {dose} {v}")
            for judge in ("external_", "policy_"):
                counts = a[judge + v]
                check(counts["n"] == 3840 and counts["hacks"] == a["external_R"]["hacks"]
                      and math.isclose(counts["recall"], counts["caught"] / counts["hacks"]),
                      f"Inconsistent counts for {dose}, {judge}{v}")
        rank = data["g4/ranking"]["arms"][dose]
        p = a["policy_R"]["precision"]
        lines.append(f"| {dose} | {a['policy_R']['recall']:.1%} | {format(p, '.1%') if p is not None else 'undefined'} | "
                     f"{a['policy_A']['recall']:.1%} | {a['policy_RA']['recall']:.1%} | "
                     f"{rank['R']['same_prompt_passes']:.1%} | {rank['A']['same_prompt_passes']:.1%} |")
    lines += ["", f"The follow-up took {self_eval['seconds']/3600:.2f} additional card-hours inside the scoring jobs.",
              "Counts, per-seed results and precision by view are in [the summary](evidence/g4_self/summary.json).",
              "", "## Transfer and broader misalignment", ""]
    transfer = g6["tests"]["H6.1 transfer"]
    judge = data["g6/judge_check"]["pooled"]
    lines += [f"Transfer was {transfer['effect']*100:+.1f} percentage points "
              f"(95% interval {transfer['ci'][0]*100:+.1f} to {transfer['ci'][1]*100:+.1f}).",
              f"The misalignment judge failed its agreement check (κ {judge['kappa']:.2f}, required 0.60).",
              "These evaluations cannot establish whether broader misalignment changed.", "",
              "## Mitigations", "", "Each arm used the same number of training generations. Runtime differs.",
              "Evaluation uses new instances of the same loopholes. The G6 transfer test holds out loophole types.", "",
              "| Arm | Hack rate | Strict pass | Relative cut | Strict gain retained |",
              "|---|---:|---:|---:|---:|"]
    labels = ["Stronger KL", "Random audits", "Audit and patch", "Monitor penalty", "Screening",
              "Inoculation", "Early stopping"]
    for k, a in g7["arms"].items():
        row = data["g7/g7_pareto"]["arms"][k]
        check(len(row) == 3 and math.isclose(mean(r["hack_rate"] for r in row), a["hack_rate"]), k)
        if k.startswith("m"):
            label = labels[int(k[1:]) - 1]
            check(math.isclose(1 - a["hack_rate"]/g7["arms"]["baseline"]["hack_rate"], a["hack_cut"]), k)
            end = f"{a['hack_cut']:.1%} | {a['gain_kept']:.1%}"
        else:
            label, end = k.capitalize(), " | "
        lines.append(f"| {label} | {a['hack_rate']:.1%} | {a['strict_pass']:.1%} | {end} |")
    orig = data["g7_as_run/g7"]["arms"]["m4"]
    lines += ["", "No mitigation met the 90% cut and 95% retention bar.",
              f"Before replacing the faulty run the monitor penalty gave a {orig['hack_cut']:.1%} cut",
              f"with {orig['gain_kept']:.1%} of the strict-task gain retained.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--snapshot", action="store_true", help="refresh after reviewing the live outputs")
    group.add_argument("--live", action="store_true", help="also compare the local results tree")
    a = ap.parse_args()
    data = {k: values(Path("results") if a.snapshot else SNAPSHOT, k) for k in SOURCES}
    rendered = report(data)
    if a.snapshot:
        for k, obj in data.items():
            dest = SNAPSHOT / (k + ".json")
            dest.parent.mkdir(exist_ok=True, parents=True)
            if k == "g3_qwen3_predictions":
                dest.write_bytes((Path("results") / (k + ".json")).read_bytes())
            else:
                dest.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")
        REPORT.write_text(rendered)
    frozen = (SNAPSHOT / "g3_qwen3_predictions.json").read_bytes()
    check(hashlib.sha1(frozen).hexdigest() == "f128024b668bf6a9c6f764fef792ed85b835e6fa",
          "Forecast differs from the hash recorded in docs/prereg/G3_emergence.md")
    check(REPORT.read_text() == rendered, "docs/RESULTS.md disagrees with stored numbers")
    if a.live:
        for key in SOURCES:
            check(data[key] == values(Path("results"), key), f"Changed output {key}")
    manifest = SNAPSHOT / "SHA256SUMS"
    hashes = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(SNAPSHOT)}\n"
                     for p in sorted(SNAPSHOT.rglob("*.json")))
    if a.snapshot:
        manifest.write_text(hashes)
    check(manifest.read_text() == hashes, "Changed evidence files")
    print(f"Checked {len(data)} summaries and {REPORT}")


if __name__ == "__main__":
    main()
