"""
80维 极简最终版 (v4): 0.99起跑 + 平均长度优化 + 纯正向奖励
"""
import sys

sys.path.insert(0, "/home/w188/g6k")

import os, glob, math, random, logging, time, argparse, copy
import numpy as np
import torch, torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import multiprocessing as mp

try:
    from fpylll import IntegerMatrix, LLL, BKZ
except ImportError:
    raise ImportError("请安装 fpylll")
try:
    from g6k.siever import Siever
except ImportError:
    raise ImportError("请确认 G6K 路径正确")

# ===================== 配置 =====================
BASIS_NUM = 80
STATE_DIM = BASIS_NUM + BASIS_NUM * (BASIS_NUM - 1) // 2 + 4
LATTICE_DIR = r""
FILE_PATTERN = "random_lattice_80_*"

# ★ 强制回到 0.99
START_LLL_DELTAS = [0.99]
GLOBAL_LLL_INTERVAL = 50
MAX_STEPS_EPISODE = 50

PPO_EPOCHS = 10
CLIP_EPS = 0.2
GAMMA = 0.99
GAE_LAMBDA = 0.95
LR_MAX = 1e-4
LR_MIN = 1e-6
WARMUP_STEPS = 1000
ENTROPY_COEF_HI = 0.30
ENTROPY_COEF_LO = 0.05
TOTAL_TRAIN_STEPS = 100_000
NUM_ENVS = 8
BATCH_SIZE = 8192
HIDDEN_DIM = 1536

FIXED_SUB_DIM = 55
SUB_START_CHOICES = list(range(0, BASIS_NUM - FIXED_SUB_DIM + 1, 5))
SIEVE_BUDGETS = [1000, 3000, 5000]
N_START = len(SUB_START_CHOICES)
N_BUDGET = len(SIEVE_BUDGETS)

MODEL_SAVE_PATH = "best_ppo_80d_planB_v4.pth"
LOG_FILE = "ppo_training_log_80d_planB_v4.txt"
BKZ_ANCHORS = [40, 50]

logging.basicConfig(filename=LOG_FILE, filemode='w',
                    level=logging.INFO, format='%(asctime)s - %(message)s')
console = logging.StreamHandler();
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)
logger = logging.getLogger()


# ===================== 工具函数 =====================
def norm_sq(row): return sum(int(x) * int(x) for x in row)


def min_norm_sq(basis): return min(norm_sq(row) for row in basis)


def max_norm_sq(basis): return max(norm_sq(row) for row in basis)


def sum_log_norm(basis): return sum(0.5 * math.log(max(norm_sq(r), 1)) for r in basis)


def has_zero_row(basis): return any(all(int(x) == 0 for x in row) for row in basis)


def sqrt_float_from_sq(nsq): return 0.0 if nsq <= 0 else math.exp(0.5 * math.log(nsq))


def load_lattice_direct(fp):
    with open(fp, 'r') as f:
        content = f.read().strip().replace('[', ' ').replace(']', ' ').replace('\n', ' ')
    nums = content.split()
    n = int(round(math.sqrt(len(nums))))
    return [[int(nums[i * n + j]) for j in range(n)] for i in range(n)]


def lll_reduction_safe(basis, delta=0.99):
    n, m = len(basis), len(basis[0])
    B_mat = IntegerMatrix.from_matrix([[int(x) for x in row] for row in basis])
    try:
        LLL.reduction(B_mat, delta=delta, method='proved', float_type='mpfr', precision=256)
        new_basis = [[int(B_mat[i, j]) for j in range(m)] for i in range(n)]
        return basis if has_zero_row(new_basis) else new_basis
    except Exception:
        return basis


def compute_state(basis, episode_start_sq, step, max_steps, last_improved=0.0, last_budget=1.0):
    n = BASIS_NUM
    B_mat = np.array(basis, dtype=np.float64)
    norm_sqs = np.sum(B_mat ** 2, axis=1)
    norm_sqs = np.maximum(norm_sqs, 1.0)

    log_lengths = 0.5 * np.log(norm_sqs)
    log_lengths = np.clip(log_lengths, -100.0, 100.0)

    dots = np.dot(B_mat, B_mat.T)
    triu_indices = np.triu_indices(n, k=1)
    dot_vals = dots[triu_indices]
    nsq_i = norm_sqs[triu_indices[0]]
    nsq_j = norm_sqs[triu_indices[1]]
    valid_mask = dot_vals != 0
    log_cos_sq = np.zeros_like(dot_vals)
    log_cos_sq[valid_mask] = 2 * np.log(np.abs(dot_vals[valid_mask])) - np.log(nsq_i[valid_mask]) - np.log(
        nsq_j[valid_mask])
    cos_vals = np.zeros_like(dot_vals)
    cos_vals[valid_mask] = np.minimum(np.abs(np.exp(0.5 * np.minimum(0.0, log_cos_sq[valid_mask]))), 1.0)

    cur_min = np.min(norm_sqs)
    start_ratio = math.log(max(episode_start_sq, 1)) - math.log(max(cur_min, 1)) \
        if episode_start_sq > 0 and cur_min > 0 else 0.0

    state = np.concatenate([
        log_lengths.astype(np.float32),
        cos_vals.astype(np.float32),
        np.array([start_ratio, step / max(max_steps, 1), last_improved, last_budget], dtype=np.float32)
    ])
    return np.clip(np.nan_to_num(state, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)


def sieve_sub_lattice(basis, start_idx, sub_dim, sieve_iters):
    n = BASIS_NUM
    end_idx = start_idx + sub_dim
    old_max_sq = max_norm_sq(basis)

    if old_max_sq > 8000 * 8000:
        return basis, False, float('inf')

    best_sq_found = float('inf')
    try:
        A = IntegerMatrix.from_matrix([[int(x) for x in row] for row in basis])
        g6k = Siever(A, params=None, seed=random.randint(0, 2 ** 31 - 1))
        g6k.initialize_local(start_idx, end_idx)

        for _ in range(sieve_iters):
            g6k.gauss_sieve()

        lifts = g6k.best_lifts(r=10)
        best_v = None

        for item in lifts:
            sub_coeffs = item[2]
            if any(abs(int(c)) > 100 for c in sub_coeffs): continue
            full_v = [0] * n
            for k in range(sub_dim):
                if k >= len(sub_coeffs): break
                coeff = int(sub_coeffs[k])
                if coeff == 0: continue
                basis_row = basis[start_idx + k]
                for j in range(n):
                    full_v[j] += coeff * basis_row[j]
            sq = sum(x * x for x in full_v)
            if 0 < sq < best_sq_found:
                best_sq_found = sq
                best_v = full_v

        # ★ 核心修改：完全放弃子格内部替换，改为全局狙击！
        if best_v is not None:
            all_lens = [norm_sq(r) for r in basis]
            worst_global = int(np.argmax(all_lens))  # 找到整个基里最长的行

            # 只要 G6K 找到的向量，比全局最长行短，就直接替换它！
            if best_sq_found < norm_sq(basis[worst_global]):
                new_basis = [r[:] for r in basis]
                new_basis[worst_global] = best_v

                if not has_zero_row(new_basis):
                    test_basis = lll_reduction_safe(new_basis, delta=0.7)
                    test_max_sq = max_norm_sq(test_basis)
                    if test_max_sq < 8000 * 8000:
                        return test_basis, True, best_sq_found
    except Exception:
        pass
    return basis, False, best_sq_found


def _worker_step(args):
    basis, start_idx, budget_idx = args
    sieve_iters = SIEVE_BUDGETS[budget_idx]
    return sieve_sub_lattice(basis, start_idx, FIXED_SUB_DIM, sieve_iters)


# ===================== 环境 =====================
class SVPEnv80:
    def __init__(self, lat_list, start_delta=0.99):
        self.lat_list = lat_list
        self.start_delta = start_delta
        self._bind_lattice(random.choice(lat_list))
        self.basis = None
        self.steps = 0
        self.no_improve = 0
        self.best_shortest_sq = 0
        self.episode_start_sq = 0
        self.has_broken_lll = False
        self.last_improved = 0.0
        self.last_budget = 0.5

    def _bind_lattice(self, info):
        self.orig_basis = info['basis']
        self.lll_min_sq = int(info['lll_min_sq'])
        self.bkz_anchors = info.get('bkz_anchors', {})

    def reset(self, fixed_lattice=None):
        if fixed_lattice is not None:
            self._bind_lattice(fixed_lattice)
        else:
            self._bind_lattice(random.choice(self.lat_list))

        self.basis = lll_reduction_safe(self.orig_basis, delta=self.start_delta)

        self.steps = 0
        self.no_improve = 0
        self.best_shortest_sq = min_norm_sq(self.basis)
        self.episode_start_sq = self.best_shortest_sq
        self.has_broken_lll = False
        self.last_improved = 0.0
        self.last_budget = 0.5

        return compute_state(self.basis, self.episode_start_sq, 0, MAX_STEPS_EPISODE, self.last_improved,
                             self.last_budget)

    def apply_step_result(self, new_basis, improved):
        if self.steps > 0 and self.steps % GLOBAL_LLL_INTERVAL == 0:
            current_min = min_norm_sq(self.basis)
            new_b = lll_reduction_safe(self.basis, delta=0.99)
            if not has_zero_row(new_b):
                new_min = min_norm_sq(new_b)
                if new_min < current_min * 1.5:
                    self.basis = new_b
        else:
            self.basis = new_basis

        self.steps += 1
        new_min_sq = min_norm_sq(self.basis)
        if new_min_sq < self.best_shortest_sq:
            self.best_shortest_sq = new_min_sq
            self.no_improve = 0
        else:
            self.no_improve += 1


class PoolEnv80:
    def __init__(self, lat_list, num_envs):
        self.envs = [SVPEnv80(lat_list, start_delta=0.99) for _ in range(num_envs)]
        ctx = mp.get_context('spawn')
        self.pool = ctx.Pool(processes=num_envs)

    def reset_all(self):
        return np.stack([e.reset() for e in self.envs], axis=0)

    def step_all(self, selections):
        args_list = []
        for i, env in enumerate(self.envs):
            start_idx = SUB_START_CHOICES[int(selections['start'][i])]
            budget_idx = int(selections['budget'][i])
            args_list.append((env.basis, start_idx, budget_idx))

        results = self.pool.map(_worker_step, args_list)
        s_next, rewards, dones, infos = [], [], [], []

        for i, (env, (new_basis, improved, best_sq_found)) in enumerate(zip(self.envs, results)):
            old_min_sq = min_norm_sq(env.basis)
            old_sum_log = sum_log_norm(env.basis)

            budget_val = SIEVE_BUDGETS[int(selections['budget'][i])]
            env.last_improved = 1.0 if improved else 0.0
            env.last_budget = budget_val / max(SIEVE_BUDGETS)

            env.apply_step_result(new_basis, improved)
            new_min_sq = min_norm_sq(env.basis)
            new_sum_log = sum_log_norm(env.basis)

            old_len = sqrt_float_from_sq(old_min_sq)
            new_len = sqrt_float_from_sq(new_min_sq)
            bkz_len = {beta: sqrt_float_from_sq(sq) for beta, sq in env.bkz_anchors.items() if sq and sq > 0}

            # ==================== 奖励函数 ====================
            reward = 0.0

            # 1. 整体健康度奖励（主信号，权重加到极大）
            if old_sum_log > 1e-8 and new_sum_log > 1e-8:
                sum_gain = old_sum_log - new_sum_log
                if sum_gain != 0:
                    reward += sum_gain * 1000.0

                    # 2. 最短向量突破（锦上添花）
            if old_len > 1e-8 and new_len > 1e-8:
                step_gain = math.log(old_len) - math.log(new_len)
                if step_gain > 0:
                    reward += step_gain * 500.0

            # 3. 极弱的成本惩罚（放心用预算）
            reward -= (budget_val / max(SIEVE_BUDGETS)) * 0.5

            # 4. 阶梯里程碑（几乎不用管，因为很难）
            if new_min_sq < env.lll_min_sq and not env.has_broken_lll:
                reward += 500.0
                env.has_broken_lll = True

            # ★ 核心修改：彻底删除 no_improve 惩罚，不再折磨智能体
            # 只要基没爆炸（超过 8000），就鼓励探索

            reward = float(np.clip(reward, 0.0, 8000.0))  # 干脆不要负奖励，全是正的
            # ====================================================

            done = env.steps >= MAX_STEPS_EPISODE
            s_next.append(
                compute_state(env.basis, env.episode_start_sq, env.steps, MAX_STEPS_EPISODE, env.last_improved,
                              env.last_budget))
            rewards.append(reward)
            dones.append(done)

            avg_len = math.exp(new_sum_log / 80.0)
            infos.append({
                'cur_shortest': new_len,
                'avg_len': avg_len,
                'lll_min': sqrt_float_from_sq(env.lll_min_sq),
                'bkz_anchors': {b: sqrt_float_from_sq(sq) for b, sq in env.bkz_anchors.items()},
            })

        return np.stack(s_next), np.array(rewards, dtype=np.float32), np.array(dones, dtype=np.float32), infos

    def reset_single(self, idx):
        return self.envs[idx].reset()

    def close(self):
        if self.pool:
            self.pool.close()
            self.pool.join()


class ActorCritic80Multi(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(STATE_DIM, HIDDEN_DIM), nn.LayerNorm(HIDDEN_DIM), nn.Tanh())
        self.fc2 = nn.Sequential(nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.LayerNorm(HIDDEN_DIM), nn.Tanh())
        self.start_head = nn.Linear(HIDDEN_DIM, N_START)
        self.budget_head = nn.Linear(HIDDEN_DIM, N_BUDGET)
        self.critic = nn.Linear(HIDDEN_DIM, 1)

    def forward(self, x):
        x = torch.clamp(torch.nan_to_num(x, nan=0.0, posinf=5.0, neginf=-5.0), -10.0, 10.0)
        h = self.fc2(self.fc1(x))
        logits = {
            'start': torch.nan_to_num(self.start_head(h), nan=0.0),
            'budget': torch.nan_to_num(self.budget_head(h), nan=0.0),
        }
        value = self.critic(h).squeeze(-1)
        return logits, torch.nan_to_num(value, nan=0.0)


class PPOAgent80Multi:
    def __init__(self):
        self.model = ActorCritic80Multi().to(DEVICE)
        try:
            self.model = torch.compile(self.model)
        except:
            pass
        self.optimizer = optim.Adam(self.model.parameters(), lr=LR_MAX)
        self.scaler = torch.amp.GradScaler('cuda')

    def get_action(self, states, det=False):
        s = torch.from_numpy(np.clip(np.nan_to_num(states, nan=0.0), -10.0, 10.0)).to(DEVICE)
        with torch.no_grad(), torch.amp.autocast('cuda'):
            logits_dict, values = self.model(s)
            actions = {}
            log_probs = torch.zeros(s.shape[0], device=DEVICE)
            for key, logits in logits_dict.items():
                dist = Categorical(logits=logits)
                if det:
                    a = logits.argmax(dim=-1)
                else:
                    a = dist.sample()
                actions[key] = a
                log_probs += dist.log_prob(a)
        actions_np = {k: v.cpu().numpy() for k, v in actions.items()}
        return actions_np, log_probs.cpu().numpy(), values.cpu().numpy()

    def update(self, states, action_dict, old_lp, adv, ret, entropy_coef):
        self.model.train()
        s = torch.from_numpy(np.clip(np.nan_to_num(states, nan=0.0), -10.0, 10.0)).to(DEVICE)
        old = torch.FloatTensor(old_lp).to(DEVICE)
        adv_t = torch.FloatTensor(adv).to(DEVICE)
        ret_t = torch.FloatTensor(ret).to(DEVICE)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + EPS)
        action_tensors = {key: torch.LongTensor(arr).to(DEVICE) for key, arr in action_dict.items()}

        total_loss, num, skipped = 0, 0, 0
        for _ in range(PPO_EPOCHS):
            idxs = np.random.permutation(len(s))
            for st in range(0, len(s), BATCH_SIZE):
                idx = idxs[st:st + BATCH_SIZE]
                with torch.amp.autocast('cuda'):
                    logits_dict, values = self.model(s[idx])

                    new_logp, ent_sum = 0, 0
                    for key, logits in logits_dict.items():
                        dist = Categorical(logits=logits)
                        new_logp += dist.log_prob(action_tensors[key][idx])
                        ent_sum += dist.entropy()
                    ent_mean = ent_sum.mean()

                    ratio = torch.exp(torch.clamp(new_logp - old[idx], -10.0, 10.0))
                    surr1 = ratio * adv_t[idx]
                    surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv_t[idx]
                    loss = -torch.min(surr1, surr2).mean() + 0.5 * F.mse_loss(values,
                                                                              ret_t[idx]) - entropy_coef * ent_mean

                if torch.isnan(loss) or torch.isinf(loss):
                    skipped += 1
                    continue

                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                total_loss += loss.item();
                num += 1

        return total_loss / max(num, 1)


class Trainer80Ultimate:
    def __init__(self, infos):
        self.infos = infos
        self.agent = PPOAgent80Multi()
        self.steps = 0
        self.start_time = time.time()

    def train(self):
        vec_env = PoolEnv80(self.infos, NUM_ENVS)
        states = vec_env.reset_all()
        logger.info(f"开始训练 80维 极简最终版 (v4)! 目标: {TOTAL_TRAIN_STEPS} 步")
        try:
            while self.steps < TOTAL_TRAIN_STEPS:
                current_lr = get_lr(self.steps, TOTAL_TRAIN_STEPS)
                for pg in self.agent.optimizer.param_groups: pg['lr'] = current_lr
                progress = self.steps / TOTAL_TRAIN_STEPS
                entropy_coef = ENTROPY_COEF_HI * (1 - progress) + ENTROPY_COEF_LO * progress

                buf_s, buf_lp, buf_r, buf_d, buf_v = [], [], [], [], []
                action_keys = ['start', 'budget']
                buf_actions = {k: [] for k in action_keys}

                for step in range(MAX_STEPS_EPISODE):
                    actions, lp, v = self.agent.get_action(states)
                    current_states = states.copy()
                    s_next, r, d, infos = vec_env.step_all(actions)

                    for i in range(NUM_ENVS):
                        if d[i]: s_next[i] = vec_env.reset_single(i)

                    buf_s.append(current_states)
                    for k in action_keys: buf_actions[k].append(actions[k])
                    buf_lp.append(lp);
                    buf_r.append(r);
                    buf_d.append(d);
                    buf_v.append(v)
                    states = s_next
                    self.steps += 1

                    if step % 10 == 0:
                        b_idx = min(range(NUM_ENVS), key=lambda i: infos[i].get('cur_shortest', float('inf')))
                        b = infos[b_idx]
                        speed = self.steps / max(time.time() - self.start_time, 1)
                        logger.info(
                            f"Step {self.steps} ({speed:.2f}/s) | E{b_idx} | PPO={b['cur_shortest']:.1f} | Avg={b['avg_len']:.1f} | LLL={b['lll_min']:.1f}")

                _, _, last_v = self.agent.get_action(states)
                buf_v.append(last_v)
                T = MAX_STEPS_EPISODE

                all_s = np.stack(buf_s, 0).transpose(1, 0, 2).reshape(-1, STATE_DIM)
                all_actions = {k: np.stack(buf_actions[k], 0).transpose(1, 0).reshape(-1) for k in action_keys}
                all_lp = np.stack(buf_lp, 0).transpose(1, 0).reshape(-1)
                all_r = np.stack(buf_r, 0).transpose(1, 0).reshape(-1)
                all_d = np.stack(buf_d, 0).transpose(1, 0).reshape(-1)
                all_v = np.stack(buf_v[:-1], 0).transpose(1, 0).reshape(-1)

                all_adv, all_ret = np.zeros_like(all_r), np.zeros_like(all_r)
                for ei in range(NUM_ENVS):
                    st = ei * T
                    ga = np.zeros(T, dtype=np.float32)
                    last_gae = 0
                    for t in reversed(range(T)):
                        mask = 1 - all_d[st + t]
                        nv = 0 if t == T - 1 else all_v[st + t + 1]
                        delta = all_r[st + t] + GAMMA * nv * mask - all_v[st + t]
                        last_gae = delta + GAMMA * GAE_LAMBDA * mask * last_gae
                        ga[t] = last_gae
                    all_adv[st:st + T] = ga
                    all_ret[st:st + T] = ga + all_v[st:st + T]

                loss = self.agent.update(all_s, all_actions, all_lp, all_adv, all_ret, entropy_coef)

                if self.steps % 2000 < NUM_ENVS:
                    state_dict = self.agent.model.state_dict()
                    if all(k.startswith('_orig_mod.') for k in state_dict.keys()):
                        state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
                    torch.save(state_dict, MODEL_SAVE_PATH)
                    logger.info(f"    [Save] 模型权重已更新 (Step {self.steps})")
        finally:
            vec_env.close()


def get_lr(step, total):
    if step < WARMUP_STEPS: return LR_MAX * (step + 1) / WARMUP_STEPS
    if step < total * 0.8: return LR_MAX
    progress = (step - WARMUP_STEPS) / max(total * 0.2, 1)
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * progress))


EPS = 1e-8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-lattices", type=int, default=50)
    parser.add_argument("--steps", type=int, default=TOTAL_TRAIN_STEPS)
    args = parser.parse_args()
    TOTAL_TRAIN_STEPS = args.steps

    logger.info("正在预处理格子...")
    files = sorted(glob.glob(os.path.join(LATTICE_DIR, FILE_PATTERN)))[:args.max_lattices]
    infos = []
    for i, fp in enumerate(files):
        basis = load_lattice_direct(fp)
        lll_sq = min_norm_sq(lll_reduction_safe(basis, 0.99))
        bkz_anchors = {}
        for beta in BKZ_ANCHORS:
            try:
                B_mat = IntegerMatrix.from_matrix([[int(x) for x in r] for r in basis])
                par = BKZ.Param(block_size=beta, strategies=BKZ.DEFAULT_STRATEGY, max_loops=1)
                BKZ.reduction(B_mat, par)
                bkz_sq = min_norm_sq([[int(B_mat[i, j]) for j in range(BASIS_NUM)] for i in range(BASIS_NUM)])
                bkz_anchors[beta] = int(bkz_sq)
            except Exception:
                bkz_anchors[beta] = None
        if bkz_anchors.get(40) is None: bkz_anchors[40] = lll_sq
        infos.append(
            {'file': os.path.basename(fp), 'basis': basis, 'lll_min_sq': int(lll_sq), 'bkz_anchors': bkz_anchors})

    trainer = Trainer80Ultimate(infos)
    trainer.train()