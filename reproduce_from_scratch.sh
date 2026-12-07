#!/usr/bin/env bash
# Rebuild every result from scratch in a fresh clone, in the order the committed results were produced
# (DECISIONS.md, Sessions 3-5):
#   A. pre-2023 run (2023 sealed): data, FinBERT, panel, regimes, all models, evaluate  -> results/
#   B. snapshot the pre-2023 data to data/processed/pre2023/ (read by the baselines)
#   C. FINAL=1 run (2023 opened): same pipeline -> results/final_2023/ (+ pooled_2018_2023/), figures
#   D. post-holdout baselines (FINAL=1) -> results/baselines/
#   E. hand check re-labelled with the fresh FinBERT scores -> results/hand_check_key_fresh.csv
# Then: python compare_to_committed.py   (fresh numbers next to the committed ones)
#
# Resumable: each finished step leaves logs/repro/<step>.done and is skipped on the next run.
# Delete logs/repro/ to start over. Logs: logs/repro/<step>.log.
# Needs: an NVIDIA GPU, ~35 GB free disk, SEC_USER_AGENT="Your Name your@email" (SEC requires it),
# and frozen/universe.csv (the S&P 500 list saved on 2026-11-07; FROZEN.md: do not re-scrape Wikipedia).
set -euo pipefail
cd "$(dirname "$0")"
unset FINAL
STEPS=logs/repro
mkdir -p "$STEPS"

run() {   # run <step-name> <command...>
    local name=$1; shift
    if [[ -f "$STEPS/$name.done" ]]; then echo "[skip] $name (done)"; return; fi
    echo "[$(date +%H:%M:%S)] $name: $*"
    local t0=$SECONDS
    if ! "$@" > "$STEPS/$name.log" 2>&1; then
        echo "FAILED: $name. Last lines of $STEPS/$name.log:"; tail -n 20 "$STEPS/$name.log"; exit 1
    fi
    touch "$STEPS/$name.done"
    echo "    done in $(( (SECONDS - t0) / 60 )) min"
}

# ---- checks -------------------------------------------------------------------------------------
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'CUDA not available: activate .venv (requirements.txt) on a machine with an NVIDIA GPU')"
[[ -n "${SEC_USER_AGENT:-}" ]] || { echo 'Set SEC_USER_AGENT first, e.g. export SEC_USER_AGENT="Your Name your@email.com"'; exit 1; }
[[ -f frozen/universe.csv ]] || { echo "frozen/universe.csv is missing (the saved 2026-11-07 S&P 500 list)."; exit 1; }
mkdir -p data/processed
cp frozen/universe.csv data/processed/universe.csv

# ---- A. pre-2023 run (FINAL unset) --------------------------------------------------------------
run A01_prices            python src/prices.py
run A02_dl_membership     python src/download_membership.py
run A03_membership        python src/membership.py
run A04_dl_fnspid_1       python src/download_fnspid.py
run A05_dl_fnspid_2       python src/download_fnspid.py Stock_news/nasdaq_exteral_data.csv
run A06_news_filter       python src/news_filter.py
run A07_finbert           python src/finbert_score.py
run A08_finbert_build     python src/finbert_score.py --build
run A09_edgar_fetch       python src/edgar.py fetch
run A10_edgar_build       python src/edgar.py build
run A11_features          python src/features.py
run A12_regimes           python src/regimes.py
run A13_pytest            python -m pytest tests/ -q
run A14_models            python src/models.py
run A15_models_m4         python src/models_m4.py
run A16_lstm              python src/lstm.py
run A17_relevance         python src/relevance.py
run A18_models_rel        python src/models_rel.py
run A19_models_irr        python src/models_irr.py
run A20_evaluate          python src/evaluate.py

# ---- B. snapshot pre-2023 data and results ------------------------------------------------------
snapshot() {
    mkdir -p data/processed/pre2023 "$STEPS/results_pre2023/tables"
    find data/processed -maxdepth 1 -type f -exec cp -p {} data/processed/pre2023/ \;
    cp -p results/*.csv "$STEPS/results_pre2023/"
    cp -p results/tables/*.tex "$STEPS/results_pre2023/tables/"
}
run B01_snapshot          snapshot

# ---- C. 2023 holdout (FINAL=1), as in DECISIONS.md Session 4b ------------------------------------
run C01_prices            env FINAL=1 python src/prices.py
run C02_membership        env FINAL=1 python src/membership.py
run C03_news_filter       env FINAL=1 python src/news_filter.py
run C04_finbert           env FINAL=1 python src/finbert_score.py
run C05_finbert_build     env FINAL=1 python src/finbert_score.py --build
run C06_edgar_fetch       env FINAL=1 python src/edgar.py fetch      # only fetches CIKs not cached yet
run C07_edgar_build       env FINAL=1 python src/edgar.py build
run C08_features          env FINAL=1 python src/features.py
run C09_regimes           env FINAL=1 python src/regimes.py
run C10_models            env FINAL=1 python src/models.py
run C11_models_m4         env FINAL=1 python src/models_m4.py
run C12_lstm              env FINAL=1 python src/lstm.py
run C13_relevance         env FINAL=1 python src/relevance.py
run C14_models_rel        env FINAL=1 python src/models_rel.py
run C15_models_irr        env FINAL=1 python src/models_irr.py
run C16_evaluate_pooled   env FINAL=1 python src/evaluate.py
run C17_figures           env FINAL=1 python src/figures.py
run C18_eval_2023         env FINAL=1 python src/eval_2023.py

# Pooled 2018-2023 tables go to results/final_2023/pooled_2018_2023/; the pre-2023 tables go back in results/.
pooled_and_restore() {
    local out=results/final_2023/pooled_2018_2023
    mkdir -p "$out/tables"
    cp -p results/*.csv "$out/"
    cp -p results/tables/*.tex "$out/tables/"
    cp -p "$STEPS/results_pre2023/"*.csv results/
    cp -p "$STEPS/results_pre2023/tables/"*.tex results/tables/
}
run C19_pooled_restore    pooled_and_restore

# ---- D. post-holdout baselines (FINAL=1), DECISIONS.md Session 5 ---------------------------------
run D01_bl_diagnostics    env FINAL=1 python src/bl_diagnostics.py
run D02_bl_profit         env FINAL=1 python src/bl_profit.py
run D03_bl_regression     env FINAL=1 python src/bl_regression.py
run D04_bl_download       env FINAL=1 python src/bl_download.py
run D05_bl_dong           env FINAL=1 python src/bl_dong.py
run D06_bl_dong_rep       env FINAL=1 python src/bl_dong_rep.py
run D07_bl_li             env FINAL=1 python src/bl_li.py
run D08_bl_table          env FINAL=1 python src/bl_table.py

# ---- E. hand check: the same 200 headlines and annotator labels, re-labelled by the fresh FinBERT run ---
run E01_hand_check        env FINAL=1 python src/hand_check_rescore.py

echo
echo "All steps done. Compare with the committed results:  python compare_to_committed.py"
