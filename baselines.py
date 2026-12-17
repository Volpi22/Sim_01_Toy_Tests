"""
=============================================================================
Therapeutic Thermostat: Clinical Baselines Evaluation
=============================================================================
This script evaluates the clinical anchors against which the AI is compared:

1. Standard of Care (SOC): A static, clinically-optimized dose with a 
   simulated "Nurse Emergency Abort" if vitals crash.
2. Adaptive Therapy: A dynamic, rule-based clinical protocol that balances 
   tumor burden and Treatment-Related Adverse Events (TRAEs) by escalating, 
   de-escalating, and employing intermittent drug holidays.
=============================================================================
"""

import os
import argparse
import numpy as np
import pandas as pd
from environment import PredictiveChemoEnv, SCENARIOS
from train import CANCER_PROFILES

# Tuning patients for the SOC dose search; disjoint from the evaluation patients (seeds 42-141).
TUNING_SEEDS = range(1000, 1015)
SOC_SEARCH_SCENARIO = "Medium Growth (Typical)"
ABORT_FRACTION = 0.90

# What SOC uses when no tier keeps every tuning patient below T_max:
#   'lowest'       -> tier 1 (25%), the lowest non-zero dose (default: treatment is
#                     not withheld; the paper states this rule)
#   'max_survival' -> the tier with the highest completion rate (ties -> lower dose)
SOC_FALLBACK_RULES = ("lowest", "max_survival")


def run_baseline_episode(env, mode, seed, scenario, soc_action):
    """Runs one baseline episode under the evaluation conditions.

    Early termination is switched off so the episode always runs to the end, but the
    threshold stays at the scenario's T_max, so the cardiac stress response matches
    the one the DRQN faces. Survival means never reaching T_max.
    """
    obs, _ = env.reset(seed=seed)
    env.apply_scenario(scenario)
    env.allow_termination = False
    true_critical_tox = env.critical_toxicity_threshold

    initial_distance = env.prev_distance
    final_distance = initial_distance
    total_reward = 0.0
    max_tox_observed = 0.0
    survived = True
    emergency_aborted = False
    abort_threshold = true_critical_tox * ABORT_FRACTION
    adaptive_action = soc_action
    terminated, truncated = False, False

    while not (terminated or truncated):
        if mode == "Standard of Care":
            if env.total_toxicity >= abort_threshold:
                emergency_aborted = True
            action = 0 if emergency_aborted else soc_action

        elif mode == "Adaptive Therapy":
            holiday_threshold = true_critical_tox * 0.85
            deescalate_threshold = true_critical_tox * 0.65
            escalate_threshold = true_critical_tox * 0.40

            if env.total_toxicity >= holiday_threshold:
                adaptive_action = 0
            elif env.total_toxicity >= deescalate_threshold:
                adaptive_action = max(1, adaptive_action - 1)
            elif env.total_toxicity < escalate_threshold and env.prev_distance > 0.5:
                adaptive_action = min(9, adaptive_action + 1)

            action = adaptive_action
        else:
            raise ValueError(f"Unknown baseline mode: {mode}")

        obs, reward, terminated, truncated, info = env.step(action)

        if env.total_toxicity >= true_critical_tox:
            survived = False

        total_reward += reward
        max_tox_observed = max(max_tox_observed, env.total_toxicity)
        final_distance = info['curr_dist']

    env.allow_termination = True
    mhr_percent = max(0.0, ((initial_distance - final_distance) / initial_distance) * 100.0)
    return {
        "survived": survived, "mhr": mhr_percent, "mat": max_tox_observed,
        "return": total_reward, "aborted": emergency_aborted,
    }


def find_optimal_static_dose(env, fallback="lowest", seeds=TUNING_SEEDS):
    """Selects the SOC tier: the highest dose such that it and every lower tier keep
    all tuning patients below T_max under the evaluation conditions (90% abort).
    If tier 1 already fails, the fallback rule decides."""
    if fallback not in SOC_FALLBACK_RULES:
        raise ValueError(f"Unknown SOC fallback rule: {fallback}")

    print(f"\n{'-'*80}")
    print(f" [SOC GRID SEARCH] Finding Optimal Standard-of-Care Dose")
    print(f" (scenario: {SOC_SEARCH_SCENARIO}, tuning seeds {seeds.start}-{seeds.stop - 1}, abort at {ABORT_FRACTION:.0%} of T_max)")
    print(f"{'-'*80}")

    search = []
    for action in range(1, 10):
        survivals = [run_baseline_episode(env, "Standard of Care", seed, SOC_SEARCH_SCENARIO, action)["survived"]
                     for seed in seeds]
        surv_rate = float(np.mean(survivals))
        search.append({"Tier": action, "Dose (%)": env.action_mapping[action] * 100, "Survival Rate": surv_rate})
        status = "SURVIVED (100%)" if surv_rate == 1.0 else f"FAILED   ({surv_rate*100:.0f}% Survival)"
        print(f"  -> Action {action} ({env.action_mapping[action]*100:>3.0f}%): {status}")

    passed = False
    best_action = None
    for row in search:
        if row["Survival Rate"] < 1.0:
            break
        best_action, passed = row["Tier"], True

    rule = "all tuning patients safe"
    if not passed:
        if fallback == "lowest":
            best_action = 1
        else:
            best_rate = max(r["Survival Rate"] for r in search)
            best_action = min(r["Tier"] for r in search if r["Survival Rate"] == best_rate)
        rule = f"fallback: {fallback}"
        print(f"  [WARNING] No tier keeps all tuning patients safe; using fallback rule '{fallback}'.")

    print(f"{'-'*80}")
    print(f" Selected Optimal SOC Action: {best_action} ({env.action_mapping[best_action]*100:.0f}%) [{rule}]")
    print(f"{'-'*80}\n")
    return best_action, passed, rule, pd.DataFrame(search)


def run_baselines(cancer_name, data_path, num_episodes=100, soc_fallback="lowest"):
    env = PredictiveChemoEnv(
        schedule_parquet_path=data_path, 
        drug_name=CANCER_PROFILES[cancer_name]['drug'], 
        tumor_zone=CANCER_PROFILES[cancer_name]['zone']
    )

    modes = ["Standard of Care", "Adaptive Therapy"]
    scenario_results = []

    optimal_soc_action, soc_passed, soc_rule, soc_search = find_optimal_static_dose(env, fallback=soc_fallback)
    os.makedirs("results", exist_ok=True)
    soc_search.to_csv(f"results/{cancer_name}_soc_tier_search.csv", index=False)
    
    for mode in modes:
        print(f"\n{'='*80}")
        print(f" EVALUATING CLINICAL BASELINE: {mode}")
        print(f"{'='*80}")
        
        for scenario in SCENARIOS:
            episodes = [run_baseline_episode(env, mode, 42 + ep_idx, scenario, optimal_soc_action)
                        for ep_idx in range(num_episodes)]

            mean_acc = np.mean([e["survived"] for e in episodes]) * 100
            mean_mhr = np.mean([e["mhr"] for e in episodes])
            mean_mat = np.mean([e["mat"] for e in episodes])
            mean_mer = np.mean([e["return"] for e in episodes])
            
            scenario_results.append({
                "Baseline Type": mode,
                "Scenario": scenario,
                "Accuracy (%)": mean_acc,
                "MHR (%)": mean_mhr,
                "MAT": mean_mat,
                "MER": mean_mer,
                "SOC Tier": optimal_soc_action,
                "SOC Dose (%)": env.action_mapping[optimal_soc_action] * 100,
                "SOC Tier Safe": soc_passed,
                "SOC Tier Tuning Survival (%)": 100 * soc_search.loc[soc_search["Tier"] == optimal_soc_action, "Survival Rate"].item(),
                "SOC Selection Rule": soc_rule,
            })
            
            print(f"{scenario:<28} | Acc: {mean_acc:>5.1f}% | MHR: {mean_mhr:>5.1f}% | MAT: {mean_mat:>5.1f}")

    df_results = pd.DataFrame(scenario_results)
    csv_path = f"results/{cancer_name}_clinical_baselines_summary.csv"
    df_results.to_csv(csv_path, index=False)
    
    print(f"\n{'='*80}")
    print(f" ALL BASELINES COMPLETE. Saved to {csv_path}")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cancer", type=str, choices=list(CANCER_PROFILES.keys()), required=True)
    parser.add_argument("--soc_fallback", choices=SOC_FALLBACK_RULES, default="lowest",
                        help="SOC tier when no tier keeps all tuning patients safe.")
    args = parser.parse_args()

    dataset_path = "datasets/1_week_sampling_schedule.parquet"
    run_baselines(args.cancer, dataset_path, num_episodes=100, soc_fallback=args.soc_fallback)
