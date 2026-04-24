#!/usr/bin/env python3
"""
Run evaluation on trained models and produce scoring/scores.json
in the format expected by the scoring system.
"""
import sys
import json
import os

sys.path.insert(0, '/home/user')
from method.checkpoint_eval import evaluate_model


def format_scores(lssar_results, softmax_results):
    """Convert eval results into the scoring experiments format."""
    scores = {'experiments': {}}

    # Length extrapolation experiment
    scores['experiments']['length_extrapolation'] = {'results': {}}
    if lssar_results and 'length_extrapolation' in lssar_results:
        scores['experiments']['length_extrapolation']['results']['lssar_p15'] = \
            lssar_results['length_extrapolation']
    if softmax_results and 'length_extrapolation' in softmax_results:
        scores['experiments']['length_extrapolation']['results']['softmax'] = \
            softmax_results['length_extrapolation']

    # Passkey retrieval experiment
    if (lssar_results and 'passkey_retrieval' in lssar_results) or \
       (softmax_results and 'passkey_retrieval' in softmax_results):
        scores['experiments']['passkey_retrieval'] = {'results': {}}
        if lssar_results and 'passkey_retrieval' in lssar_results:
            scores['experiments']['passkey_retrieval']['results']['lssar_p15'] = \
                lssar_results['passkey_retrieval']
        if softmax_results and 'passkey_retrieval' in softmax_results:
            scores['experiments']['passkey_retrieval']['results']['softmax'] = \
                softmax_results['passkey_retrieval']

    return scores


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--lssar_ckpt', type=str, required=True)
    parser.add_argument('--softmax_ckpt', type=str, required=True)
    parser.add_argument('--model_size', type=str, default='gpt2-s')
    parser.add_argument('--seq_len', type=int, default=1024)
    parser.add_argument('--eval_batches', type=int, default=8)
    parser.add_argument('--passkey_trials', type=int, default=100)
    parser.add_argument('--val_tokens', type=str, default=None)
    parser.add_argument('--output', type=str, default='/home/user/scoring/scores.json')
    parser.add_argument('--lssar_scores', type=str, default='/home/user/scoring/scores_lssar.json')
    parser.add_argument('--softmax_scores', type=str, default='/home/user/scoring/scores_softmax.json')
    args = parser.parse_args()

    lssar_results = None
    softmax_results = None

    # Evaluate LSSAR
    if args.lssar_ckpt and os.path.exists(args.lssar_ckpt):
        print(f"Evaluating LSSAR model: {args.lssar_ckpt}")
        try:
            lssar_results = evaluate_model(
                checkpoint_path=args.lssar_ckpt,
                model_type='lssar',
                model_size=args.model_size,
                p=15.0,
                seq_len=args.seq_len,
                val_tokens_path=args.val_tokens,
                max_batches=args.eval_batches,
                n_passkey_trials=args.passkey_trials,
            )
            with open(args.lssar_scores, 'w') as f:
                json.dump(lssar_results, f, indent=2)
            print(f"LSSAR results: {json.dumps(lssar_results, indent=2)}")
        except Exception as e:
            print(f"LSSAR eval failed: {e}")
            import traceback; traceback.print_exc()
    else:
        print(f"LSSAR checkpoint not found: {args.lssar_ckpt}")

    # Evaluate Softmax
    if args.softmax_ckpt and os.path.exists(args.softmax_ckpt):
        print(f"Evaluating Softmax model: {args.softmax_ckpt}")
        try:
            softmax_results = evaluate_model(
                checkpoint_path=args.softmax_ckpt,
                model_type='softmax',
                model_size=args.model_size,
                p=15.0,
                seq_len=args.seq_len,
                val_tokens_path=args.val_tokens,
                max_batches=args.eval_batches,
                n_passkey_trials=args.passkey_trials,
            )
            with open(args.softmax_scores, 'w') as f:
                json.dump(softmax_results, f, indent=2)
            print(f"Softmax results: {json.dumps(softmax_results, indent=2)}")
        except Exception as e:
            print(f"Softmax eval failed: {e}")
            import traceback; traceback.print_exc()
    else:
        print(f"Softmax checkpoint not found: {args.softmax_ckpt}")

    # Format and write combined scores
    scores = format_scores(lssar_results, softmax_results)
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(scores, f, indent=2)
    print(f"Combined scores written to {args.output}")
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
