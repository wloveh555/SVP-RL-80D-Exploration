"""
80维 Plan B v4 验证脚本 (全局最长行替换版)
目标测试: best_ppo_80d_planB_v4.pth
"""
import os
import glob
import time
import torch
import numpy as np
import math
from torch.distributions import Categorical

# 导入最新的训练代码模块
import train_80d_planB_v2 as pro_lib

# ================= 配置 =================
NUM_EVAL_LATTICES = 5  # 验证 5 个格子
EVAL_EPISODES_PER_LATTICE = 3  # 每个格子跑 3 次取最好
MAX_EVAL_STEPS = 50  # 与训练一致
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "best_ppo_80d_planB_v4.pth"
LATTICE_DIR = r""


def load_lattice_direct(fp):
    with open(fp, 'r') as f:
        content = f.read().strip().replace('[', ' ').replace(']', ' ').replace('\n', ' ')
    nums = content.split()
    n = int(round(math.sqrt(len(nums))))
    return [[int(nums[i * n + j]) for j in range(n)] for i in range(n)]


def evaluate_agent(model_weights, info, use_random=False):
    env = pro_lib.SVPEnv80([info], start_delta=0.99)
    # 强制起点为 LLL(0.99)
    env.basis = pro_lib.lll_reduction_safe(info['basis'], delta=0.99)
    env.steps = 0
    env.best_shortest_sq = pro_lib.min_norm_sq(env.basis)
    env.episode_start_sq = env.best_shortest_sq
    env.last_improved = 0.0
    env.last_budget = 0.5

    # 初始状态
    state = pro_lib.compute_state(env.basis, env.episode_start_sq, 0, MAX_EVAL_STEPS, 0.0, 0.5)

    if not use_random:
        agent = pro_lib.ActorCritic80Multi().to(DEVICE)
        if model_weights is not None:
            agent.load_state_dict(model_weights)
        agent.eval()

    stats = {
        'start_counts': {idx: 0 for idx in range(len(pro_lib.SUB_START_CHOICES))},
        'budget_counts': {idx: 0 for idx in range(len(pro_lib.SIEVE_BUDGETS))},
        'improved_steps': 0,
        'g6k_found_short': 0
    }

    t0 = time.time()
    for step in range(MAX_EVAL_STEPS):
        if use_random:
            a_start = np.random.randint(0, len(pro_lib.SUB_START_CHOICES))
            a_budget = np.random.randint(0, len(pro_lib.SIEVE_BUDGETS))
        else:
            s_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            with torch.no_grad(), torch.amp.autocast('cuda'):
                logits_dict, _ = agent(s_t)
                # 使用采样展示模型真实能力
                a_start = Categorical(logits=logits_dict['start']).sample().item()
                a_budget = Categorical(logits=logits_dict['budget']).sample().item()

            stats['start_counts'][a_start] += 1
            stats['budget_counts'][a_budget] += 1

        start_idx = pro_lib.SUB_START_CHOICES[a_start]
        budget = pro_lib.SIEVE_BUDGETS[a_budget]

        old_min_sq = pro_lib.min_norm_sq(env.basis)

        # 执行 v4 版：全局替换
        new_basis, improved, best_sq_found = pro_lib.sieve_sub_lattice(env.basis, start_idx, pro_lib.FIXED_SUB_DIM,
                                                                       budget)

        if best_sq_found < pro_lib.max_norm_sq(env.basis):
            stats['g6k_found_short'] += 1

        env.last_improved = 1.0 if improved else 0.0
        env.last_budget = budget / max(pro_lib.SIEVE_BUDGETS)

        env.apply_step_result(new_basis, improved)
        new_min_sq = pro_lib.min_norm_sq(env.basis)

        if new_min_sq < old_min_sq:
            stats['improved_steps'] += 1

        state = pro_lib.compute_state(env.basis, env.episode_start_sq, step, MAX_EVAL_STEPS, env.last_improved,
                                      env.last_budget)

    t_elapsed = time.time() - t0

    # 最终基的几何平均长度
    final_avg_len = math.exp(pro_lib.sum_log_norm(env.basis) / 80.0)

    final_stats = None
    if not use_random:
        best_start = pro_lib.SUB_START_CHOICES[max(stats['start_counts'], key=stats['start_counts'].get)]
        best_budget = pro_lib.SIEVE_BUDGETS[max(stats['budget_counts'], key=stats['budget_counts'].get)]
        final_stats = {
            'start': best_start,
            'budget': best_budget,
            'improved_steps': stats['improved_steps'],
            'g6k_found_short': stats['g6k_found_short'],
            'avg_len': final_avg_len
        }

    return env.best_shortest_sq, final_stats, t_elapsed


def main():
    print(f"正在加载测试集 (限制 {NUM_EVAL_LATTICES} 个)...")
    files = sorted(glob.glob(os.path.join(LATTICE_DIR, pro_lib.FILE_PATTERN)))[:NUM_EVAL_LATTICES]

    test_infos = []
    for fp in files:
        basis = load_lattice_direct(fp)
        lll99_sq = pro_lib.min_norm_sq(pro_lib.lll_reduction_safe(basis, 0.99))

        bkz40_sq = None
        try:
            from fpylll import IntegerMatrix, BKZ
            B_mat = IntegerMatrix.from_matrix([[int(x) for x in r] for r in basis])
            par = BKZ.Param(block_size=40, strategies=BKZ.DEFAULT_STRATEGY, max_loops=1)
            BKZ.reduction(B_mat, par)
            bkz40_sq = pro_lib.min_norm_sq([[int(B_mat[i, j]) for j in range(80)] for i in range(80)])
        except Exception:
            bkz40_sq = lll99_sq

        # 训练代码需要的键名
        test_infos.append({
            'file': os.path.basename(fp),
            'basis': basis,
            'lll_min_sq': int(lll99_sq),
            'bkz_anchors': {40: int(bkz40_sq)}
        })

    print(f"正在加载模型权重: {MODEL_PATH}")
    model_weights = None
    if os.path.exists(MODEL_PATH):
        model_weights = torch.load(MODEL_PATH, map_location=DEVICE)
    else:
        print(f"❌ 未找到 {MODEL_PATH}，请确认文件路径！")
        return

    print("\n" + "=" * 110)
    print(
        f"{'Lattice':<20} | {'Method':<10} | {'Best Len':<10} | {'vs LLL(0.99)':<12} | {'vs BKZ40':<12} | {'Avg Len':<10} | {'Time':<6}")
    print("-" * 110)

    total_ppo_break, total_rand_break = 0, 0
    total_ppo_approx, total_ppo_kill = 0, 0

    for info in test_infos:
        lll_len = pro_lib.sqrt_float_from_sq(info['lll_min_sq'])
        bkz40_len = pro_lib.sqrt_float_from_sq(info['bkz_anchors'][40])

        ppo_results, random_results = [], []
        ppo_stats, ppo_time = None, 0

        for _ in range(EVAL_EPISODES_PER_LATTICE):
            if model_weights is not None:
                res, stats, t_el = evaluate_agent(model_weights, info, use_random=False)
                ppo_results.append(res)
                ppo_stats = stats
                ppo_time = t_el
            random_results.append(evaluate_agent(None, info, use_random=True)[0])

        random_len = pro_lib.sqrt_float_from_sq(min(random_results))

        if random_len < lll_len: total_rand_break += 1

        if model_weights is not None:
            ppo_len = pro_lib.sqrt_float_from_sq(min(ppo_results))

            ppo_vs_lll99 = ppo_len / lll_len
            ppo_vs_bkz40 = ppo_len / bkz40_len

            if ppo_len < lll_len: total_ppo_break += 1
            if ppo_len <= bkz40_len:
                total_ppo_kill += 1
            elif ppo_len <= bkz40_len * 1.15:
                total_ppo_approx += 1

            print(
                f"{info['file'][:18]:<20} | {'LLL(0.99)':<10} | {lll_len:<10.1f} | {'100.00% (基准)':<12} | {'-':<12} | {'-':<10} | {'-':<6}")
            print(
                f"{'':<20} | {'Random':<10} | {random_len:<10.1f} | {random_len / lll_len:<12.2%} | {'-':<12} | {'-':<10} | {'-':<6}")
            print(
                f"{'':<20} | {'PPO V4':<10} | {ppo_len:<10.1f} | {ppo_vs_lll99:<12.2%} | {ppo_vs_bkz40:<12.2%} | {ppo_stats['avg_len']:<10.1f} | {ppo_time:<6.1f}s")

            if ppo_stats:
                print(
                    f"  └─ [行为画像] 常用: 起点={ppo_stats['start']}, 预算={ppo_stats['budget']} | 成功替换步数={ppo_stats['improved_steps']}/50 | G6K挖出更短={ppo_stats['g6k_found_short']}/50")
        print("-" * 110)

    print("\n📊 [最终评估汇总]")
    print(f"总测试格子数: {len(test_infos)}")
    print(f"Random Agent LLL 突破率: {total_rand_break / len(test_infos):.1%}")
    if model_weights is not None:
        print(f"PPO V4    LLL(0.99)突破率: {total_ppo_break / len(test_infos):.1%}")
        print(f"PPO V4    逼近 BKZ40 率 (<1.15x): {total_ppo_approx / len(test_infos):.1%}")
        print(f"PPO V4    反杀 BKZ40 率 (<=1.0x): {total_ppo_kill / len(test_infos):.1%}")


if __name__ == "__main__":
    main()