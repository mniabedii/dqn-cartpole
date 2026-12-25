from statistics import mean, stdev

from evaluate_dqn import evaluate_policy
from training import MAX_STEPS, train

SEEDS = [42, 1, 2]
TEST_EPISODES = 100
TEST_SEED = 3000


def run_seed(seed):
    print(f"Training seed: {seed}", flush=True)
    final_model, best_model = train(MAX_STEPS, seed)
    scores = []

    for label, model in [("Final", final_model), ("Best checkpoint", best_model)]:
        rewards = evaluate_policy(model, TEST_EPISODES, TEST_SEED)
        score = mean(rewards)
        print(
            f"Seed {seed} | {label}: mean={score:.2f}, min={min(rewards):.0f}, "
            f"max={max(rewards):.0f}, full-length episodes={rewards.count(500.0)}/{TEST_EPISODES}",
            flush=True,
        )
        scores.append(score)

    return tuple(scores)


if __name__ == "__main__":
    final_scores, best_scores = zip(*(run_seed(seed) for seed in SEEDS))

    for label, scores in [("Final", final_scores), ("Best checkpoint", best_scores)]:
        print(f"{label} | Mean across training seeds: {mean(scores):.2f}")
        if len(scores) > 1:
            print(
                f"{label} | Standard deviation across training seeds: {stdev(scores):.2f}"
            )
