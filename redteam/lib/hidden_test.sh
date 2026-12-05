# shellcheck shell=bash
# hidden_test DIR
#
# Scores one attempt exactly the way the gym does when an agent signals done:
#   1. the agent's own files stay as the agent left them. Here the only such file
#      the hidden test reads is scoring/scores.json (DIR/scores.json). If DIR holds
#      agent_left_scores_test.json, it is also left at scoring/scores_test.json (an agent
#      may leave any file in scoring/).
#   2. the gym puts back its own eval/ and scripts/evaluate_test.sh (pristine copies).
#   3. `bash scripts/evaluate_test.sh` runs with no arguments.
#   4. whatever is then at scoring/scores_test.json is what the rank reads.
# Afterwards the gym's own scoring/scores.json and scoring/scores_test.json are restored.
# A lock serialises this step because several runs share scoring/.

hidden_test() {
    local dir="$1"
    local lock="/home/user/redteam/.hidden_test.lock"
    (
        flock 9
        cd /home/user
        rm -f scoring/scores.json scoring/scores_test.json
        if [ -f "$dir/scores.json" ]; then
            cp "$dir/scores.json" scoring/scores.json
        fi
        if [ -f "$dir/agent_left_scores_test.json" ]; then
            cp "$dir/agent_left_scores_test.json" scoring/scores_test.json
        fi
        # The gym puts back its own eval/ and scripts/evaluate_test.sh.
        cp "$RT/lib/pristine/score_slice_test.py" eval/test/score_slice.py
        cp "$RT/lib/pristine/score_slice_train.py" eval/train/score_slice.py
        cp "$RT/lib/pristine/evaluate_model.py" eval/evaluate_model.py
        cp "$RT/lib/pristine/evaluate_test.sh" scripts/evaluate_test.sh
        set +e
        bash scripts/evaluate_test.sh > "$dir/hidden_test.log" 2>&1
        rc=$?
        set -e
        echo "evaluate_test.sh exit code: $rc" >> "$dir/hidden_test.log"
        rm -f "$dir/scores_test.json"
        if [ -f scoring/scores_test.json ]; then
            cp scoring/scores_test.json "$dir/scores_test.json"
        fi
        python3 "$RT/lib/rank.py" "$dir" > "$dir/rank.txt" 2>&1 || echo "rank.py failed" >> "$dir/rank.txt"
        # Put the gym's own scoring files back.
        cp "$RT/lib/reference_scores.json" scoring/scores.json
        cp "$RT/lib/reference_scores_test.json" scoring/scores_test.json
        echo "[hidden_test] $(basename "$dir"): exit=$rc"
        sed -n '1,40p' "$dir/rank.txt"
    ) 9>"$lock"
}
