#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
獨立碰撞真值標記腳本 (independent_labeler.py)
嚴格依據 SZD_Core_Spec_v0.1 數學閉式解與二分法實作，絕不讀取任何原始偵測或標記欄位。
僅依賴 Python 標準函式庫與 numpy。

================================================================================
【規格歧義與實作解讀聲明 (Explicit Interpretations of Ambiguities)】
================================================================================
1. 多項式係數與導數計算：
   - 規格 (Sec. 1) 定義當 beta(t) = 0 時，P_t(z) = sum_{m=0}^{floor(N/2)} ((alpha * t)^m / m!) * P_0^{(2m)}(z)。
   - 輸入的 `initial_poly_coeffs_ascending` 為升冪排列 [c_0, c_1, ..., c_N]（對應 c_0 + c_1*z + ... + c_N*z^N）。
   - 若輸入非嚴格首一（monic, c_N != 1），計算時保留原始升冪係數（求根與導數比例不受非零常數倍影響）；若 `initial_poly_coeffs_ascending` 缺失，則由 `initial_real_roots` 展開為首一多項式。

2. 虛部容許值 (IMAG_TOL) 的選定：
   - 選用 IMAG_TOL = 1e-8。
   - 理由：numpy.roots 求解伴隨矩陣特徵值時，雙精度浮點數（machine epsilon ~2.22e-16）在重根（碰撞臨界點，重數 k >= 2）附近的條件數惡化，數值誤差約為 O(eps^{1/k})。對於二重根碰撞，eps^{1/2} ~ 1.49e-8，因此 1e-8 可有效區分「真實已分離的共軛複根」與「數值計算誤差造成的微小虛部」。此值會一併記錄於統計摘要及輸出中。

3. 根的索引約定與 `true_pairs` 索引基準（關鍵潛在歧義）：
   - 需求第 3 點：「取事件前極短時間（例如 1e-5）的實根，由小到大排序，選相鄰間距最小的 m 對，記為 (k, k+1)，k 為該排序中的索引。」
   - 需求第 5 點（前次說明）：「實根由小到大在前，複根在後（依實部再依虛部排序）；窗口時刻 t 的索引，以該時刻的根排序為準。」
   - 採用解讀：
     (a) 在事件發生前極短時間 t_pre = max(0.0, t_c - 1e-5) 時，將該時刻所有「實根」依實部由小到大排序（索引 0, 1, ..., n_real-1），選取相鄰間距 (r_{k+1} - r_k) 最小的 m 個互不重疊相鄰根對 (k, k+1)（若同時多對碰撞，採用貪婪不重疊選取最小間距對，避免單一根同時被配對兩次）。
     (b) 對於窗口時刻 t：若 t 與 t_pre 之間未發生其他碰撞，實根的相對順序保持不變（由小到大排在最前面，索引 0..n_real-1），因此 `true_pairs` 中的 (k, k+1) 同時也是窗口時刻 t 排序陣列中的索引。若在 (t, t_c) 之間還發生過更早的碰撞，導致參與 t_c 碰撞的根在時刻 t 的索引與 t_pre 時不同，本腳本會透過「最小距離二分匹配 (Hungarian / greedy nearest-neighbor tracking)」將 t_pre 的碰撞根對映射回窗口時刻 t 的根索引陣列，確保索引嚴格對齊窗口時刻 t 的根排序。

4. `true_pairs` 的輸出條件與格式：
   - 需求：「true_pairs（pos 時才填）」。
   - 採用解讀：當 `label == "pos"` 時，`true_pairs` 為二維整數列表（例如 `[[1, 2]]` 或多對時的 `[[0, 1], [3, 4]]`）；當 `label` 為 `"amb"` 或 `"neg"` 時，`true_pairs` 設為 `null`（JSON 中的 `null`，即 Python `None`）。

5. 邊界條件與區間開閉：
   - 事件定義：掃描時間網格 [0, t_max_scan]，步長 dt_scan = 0.002。若網格點 t_i 與 t_{i+1} 滿足 n_real(t_{i+1}) < n_real(t_i)，則判定該區間內發生實根減少事件，並以二分法迭代 60 次（>= 50 次，時間解析度達 0.002 / 2^60 ~ 1.7e-21）定位臨界時刻 t_c。
   - 若 t_c 落在網格點上（例如 t_0），二分法收斂於該點。
   - 下一事件判定：嚴格在窗口時刻 t 之後的事件，即 `t_c > t + 1e-12`（避免浮點數誤差將已發生的碰撞誤判為未來事件）。
   - 標籤區間：`tau_next <= 0.06` 為 `"pos"`；`0.06 < tau_next <= 0.12` 為 `"amb"`；`tau_next > 0.12` 或無後續事件為 `"neg"`。

6. 系統 ID 解析與對應：
   - 從 `observations.jsonl.gz` 讀取每行的 `window_id`（格式 `B-N{N}-s{系統}-r{試驗}-t{時刻}`）與 `t`。
   - 解析 `s{系統}` 對應 `system_spec.jsonl.gz` 中的 `system_id`（支援字串直接比對，如 `"s0"` 對應 `system_id="s0"` 或 `system_id=0`）。
================================================================================
"""

import gzip
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


# ==============================================================================
# 常數設定
# ==============================================================================
IMAG_TOL: float = 1e-8          # 判斷「實根」的虛部容許值 |Im(z)| <= IMAG_TOL
SCAN_STEP: float = 0.002        # 粗掃描時間步長
BISECT_ITERS: int = 60          # 二分法迭代次數（>= 50）
PRE_EVENT_EPS: float = 1e-5     # 事件前取樣極短時間偏移量
FUTURE_EPS: float = 1e-12       # 嚴格大於 t 的數值容許誤差

POS_THRESHOLD: float = 0.06     # pos 上限 (<= 0.06)
AMB_THRESHOLD: float = 0.12     # amb 上限 (0.06 < tau <= 0.12)

SYSTEM_SPEC_PATH = "system_spec.jsonl.gz"
OBSERVATIONS_PATH = "observations.jsonl.gz"
OUTPUT_LABELS_PATH = "labels.jsonl"
OUTPUT_SUMMARY_PATH = "summary_stats.json"


# ==============================================================================
# 核心數學求解器：SZD 熱流閉式解 (beta = 0)
# ==============================================================================
def compute_poly_coeffs_at_t(coeffs_asc: np.ndarray, alpha: float, t: float) -> np.ndarray:
    """
    依據 SZD Core Spec v0.1 Section 1 (beta = 0):
        P_t(z) = sum_{m=0}^{floor(N/2)} ((alpha * t)^m / m!) * P_0^{(2m)}(z)

    參數:
        coeffs_asc: 升冪多項式係數 [c_0, c_1, ..., c_N]，對應 sum_{k=0}^N c_k * z^k
        alpha: 帶正負號的擴散係數 alpha_signed
        t: 時間 t >= 0

    回傳:
        t 時刻的降冪多項式係數 [a_N, a_{N-1}, ..., a_0]，供 numpy.roots 使用
    """
    N = len(coeffs_asc) - 1
    if N < 1:
        return coeffs_asc[::-1].copy()

    # 預先計算階乘表
    max_m = N // 2
    coeffs_t_asc = np.zeros(N + 1, dtype=np.float64)

    at = alpha * t
    at_pow = 1.0  # (alpha * t)^m
    m_fact = 1.0  # m!

    # 預計算 0..N 的階乘
    fact = [math.factorial(k) for k in range(N + 1)]

    for m in range(max_m + 1):
        if m > 0:
            at_pow *= at
            m_fact *= m
        scale = at_pow / m_fact

        # P_0^{(2m)}(z) 的第 j 次項係數（對應 z^j，其中 0 <= j <= N - 2m）
        # 為 c_{j + 2m} * (j + 2m)! / j!
        two_m = 2 * m
        for j in range(N - two_m + 1):
            deriv_factor = fact[j + two_m] / fact[j]
            coeffs_t_asc[j] += scale * coeffs_asc[j + two_m] * deriv_factor

    # 轉為降冪排列供 np.roots 使用
    return coeffs_t_asc[::-1]


def sort_roots_by_convention(roots: np.ndarray, imag_tol: float = IMAG_TOL) -> Tuple[np.ndarray, np.ndarray]:
    """
    依據根的索引約定排序：
    - 實根（|Im(z)| <= imag_tol）由小到大排在前面（取實部）
    - 複根（|Im(z)| > imag_tol）排在後面，依實部由小到大、再依虛部由小到大排序

    回傳:
        real_roots_sorted: 1D float array，所有實根（已由小到大排序）
        all_roots_sorted: 1D complex array，依約定排序的所有 N 個根
    """
    is_real = np.abs(roots.imag) <= imag_tol
    real_part = roots[is_real].real
    real_order = np.argsort(real_part)
    real_roots_sorted = real_part[real_order]

    complex_roots = roots[~is_real]
    if len(complex_roots) > 0:
        # lexsort 最後一個鍵為主鍵：先比 real，再比 imag
        comp_order = np.lexsort((complex_roots.imag, complex_roots.real))
        complex_roots_sorted = complex_roots[comp_order]
    else:
        complex_roots_sorted = np.array([], dtype=np.complex128)

    all_roots_sorted = np.concatenate([real_roots_sorted.astype(np.complex128), complex_roots_sorted])
    return real_roots_sorted, all_roots_sorted


def get_roots_at_t(coeffs_asc: np.ndarray, alpha: float, t: float, imag_tol: float = IMAG_TOL) -> Tuple[np.ndarray, np.ndarray]:
    """計算時刻 t 的實根陣列與完整排序根陣列。"""
    coeffs_desc = compute_poly_coeffs_at_t(coeffs_asc, alpha, t)
    # 處理最高次項可能極小的保護（理論上首一係數守恆）
    roots = np.roots(coeffs_desc)
    return sort_roots_by_convention(roots, imag_tol=imag_tol)


# ==============================================================================
# 碰撞事件偵測與二分法定位
# ==============================================================================
def select_colliding_pairs_pre_event(real_roots_pre: np.ndarray, num_pairs_lost: int) -> List[Tuple[int, int]]:
    """
    取事件前極短時間（已由小到大排序的 real_roots_pre），
    選出相鄰間距最小的 m = num_pairs_lost 對互不重疊的相鄰實根索引對 (k, k+1)。
    """
    n_r = len(real_roots_pre)
    if num_pairs_lost <= 0 or n_r < 2:
        return []

    # 計算所有相鄰間距 (diff, k)
    diffs = []
    for k in range(n_r - 1):
        diffs.append((float(real_roots_pre[k + 1] - real_roots_pre[k]), k))
    diffs.sort(key=lambda x: x[0])

    selected_k = []
    used_indices = set()
    for _, k in diffs:
        if k not in used_indices and (k + 1) not in used_indices:
            selected_k.append(k)
            used_indices.add(k)
            used_indices.add(k + 1)
            if len(selected_k) == num_pairs_lost:
                break

    selected_k.sort()
    return [(k, k + 1) for k in selected_k]


def map_pairs_to_window_indices(
    real_roots_pre: np.ndarray,
    pre_pairs: List[Tuple[int, int]],
    all_roots_at_window: np.ndarray,
    num_real_at_window: int
) -> List[List[int]]:
    """
    將事件前 t_pre 的碰撞實根對，對齊到窗口時刻 t 的根排序索引。
    - 若 t 與 t_pre 之間無其他碰撞（最常見情況，即 t_c 為 t 之後的第一個事件，
      且 t_pre = max(t, t_c - 1e-5)），實根無交叉，索引 (k, k+1) 直接對應。
    - 若 t 與 t_pre 之間存在距離差（例如在 t 與 t_c 之間發生過另一場無關碰撞），
      則透過 t 時刻實根與 t_pre 碰撞根值的最鄰近不重複匹配，精確對應回窗口時刻 t 的索引。
    """
    if not pre_pairs:
        return []

    # 若窗口時刻的實根數量與 t_pre 相同，因簡單實根軌跡在無碰撞區間內不會交叉，
    # 由小到大的相對索引完全一致！
    if num_real_at_window == len(real_roots_pre):
        return [[int(k), int(k + 1)] for (k, _) in pre_pairs]

    # 若 t 與 t_pre 之間發生過其他碰撞導致實根數量不同，則在窗口時刻的實根中尋找最接近的值
    win_real_roots = all_roots_at_window[:num_real_at_window].real
    mapped_pairs = []
    used_win_idx = set()

    for (k1, k2) in pre_pairs:
        target_vals = [real_roots_pre[k1], real_roots_pre[k2]]
        pair_win_idx = []
        for val in target_vals:
            best_idx = -1
            best_dist = float("inf")
            for idx, w_val in enumerate(win_real_roots):
                if idx not in used_win_idx:
                    dist = abs(float(w_val) - float(val))
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = idx
            if best_idx != -1:
                used_win_idx.add(best_idx)
                pair_win_idx.append(int(best_idx))
        if len(pair_win_idx) == 2:
            pair_win_idx.sort()
            mapped_pairs.append(pair_win_idx)

    return mapped_pairs


def find_collision_events_for_system(
    coeffs_asc: np.ndarray,
    alpha: float,
    t_scan_max: float,
    scan_step: float = SCAN_STEP,
    bisect_iters: int = BISECT_ITERS,
    imag_tol: float = IMAG_TOL
) -> List[Dict[str, Any]]:
    """
    在 [0, t_scan_max] 區間內掃描所有「實根數量減少」的碰撞事件，
    並以二分法精確定位事件時刻 t_c 與事件前極短時間的碰撞實根資訊。
    """
    events: List[Dict[str, Any]] = []

    # 若 alpha == 0，多項式不隨時間演化，無碰撞事件
    if alpha == 0.0:
        return events

    n_steps = int(math.ceil(t_scan_max / scan_step))
    t_prev = 0.0
    real_prev, _ = get_roots_at_t(coeffs_asc, alpha, t_prev, imag_tol=imag_tol)
    count_prev = len(real_prev)

    for step in range(1, n_steps + 1):
        t_curr = min(step * scan_step, t_scan_max)
        real_curr, _ = get_roots_at_t(coeffs_asc, alpha, t_curr, imag_tol=imag_tol)
        count_curr = len(real_curr)

        if count_curr < count_prev:
            # 發現實根數量下降區間 [t_prev, t_curr]，執行二分法定位臨界時刻
            lo = t_prev
            hi = t_curr
            count_lo = count_prev

            for _ in range(bisect_iters):
                mid = 0.5 * (lo + hi)
                real_mid, _ = get_roots_at_t(coeffs_asc, alpha, mid, imag_tol=imag_tol)
                if len(real_mid) < count_lo:
                    hi = mid
                else:
                    lo = mid

            t_c = 0.5 * (lo + hi)
            # 確認事件前後的實根數量變化
            # 為避免事件前取樣跨過更早的事件，t_pre 至少不小於 t_prev
            t_pre = max(t_prev, t_c - PRE_EVENT_EPS)
            if t_pre >= t_c:
                t_pre = lo

            real_pre, _ = get_roots_at_t(coeffs_asc, alpha, t_pre, imag_tol=imag_tol)
            real_post, _ = get_roots_at_t(coeffs_asc, alpha, hi, imag_tol=imag_tol)

            delta_real = len(real_pre) - len(real_post)
            # 理論上每次一對實根相撞變成共軛複根，delta_real 為偶數，失去 m = delta_real // 2 對
            # 若數值上剛好落在重根點上導致 delta_real 為奇數，向上取整確保至少 1 對
            m_pairs = max(1, (delta_real + 1) // 2) if delta_real > 0 else 1

            pre_pairs = select_colliding_pairs_pre_event(real_pre, m_pairs)

            events.append({
                "t_c": float(t_c),
                "t_pre": float(t_pre),
                "real_pre": real_pre,
                "pre_pairs": pre_pairs,
                "delta_real": int(delta_real),
                "m_pairs": int(m_pairs),
            })

        t_prev = t_curr
        count_prev = count_curr

    return events


# ==============================================================================
# 輔助解析與 I/O 函數
# ==============================================================================
WINDOW_ID_PATTERN = re.compile(r"^B-N(?P<N>\d+)-s(?P<sys>[^-]+)-r(?P<trial>\d+)-t(?P<t_str>.+)$")


def parse_system_key_from_window_id(window_id: str) -> str:
    """從 window_id (B-N{N}-s{系統}-r{試驗}-t{時刻}) 解析出系統識別字串。"""
    m = WINDOW_ID_PATTERN.match(window_id.strip())
    if m:
        return "B-N%s-s%s" % (m.group("N"), m.group("sys"))  # PATCH: key = full system_id (system indices repeat across N)
    # 備用切分邏輯
    parts = window_id.strip().split("-")
    for p in parts:
        if p.startswith("s"):
            return p[1:]
    raise ValueError(f"無法解析 window_id 的系統欄位: {window_id}")


def load_system_specs(path: str) -> Dict[str, Dict[str, Any]]:
    """
    讀取 system_spec.jsonl.gz。
    僅讀取規格參數欄位：system_id, N, alpha_signed, initial_real_roots,
    initial_poly_coeffs_ascending, dt, window_times_per_trial, n_trials。
    """
    specs: Dict[str, Dict[str, Any]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sys_id_raw = row["system_id"]
            sys_id_str = str(sys_id_raw)
            # 同時支援 "s0" 或 "0" 形式的對應鍵
            norm_key = sys_id_str  # PATCH: system_id used as-is

            N = int(row["N"])
            alpha_signed = float(row["alpha_signed"])

            if "initial_poly_coeffs_ascending" in row and row["initial_poly_coeffs_ascending"] is not None:
                coeffs_asc = np.array(row["initial_poly_coeffs_ascending"], dtype=np.float64)
            else:
                # 若無多項式係數，由 initial_real_roots 展開為首一多項式（升冪）
                init_roots = np.array(row["initial_real_roots"], dtype=np.float64)
                coeffs_desc = np.poly(init_roots)
                coeffs_asc = coeffs_desc[::-1].astype(np.float64)

            window_times = row.get("window_times_per_trial") or []
            max_spec_t = max([float(x) for x in window_times]) if len(window_times) > 0 else 0.0

            specs[norm_key] = {
                "system_id": sys_id_raw,
                "N": N,
                "alpha_signed": alpha_signed,
                "coeffs_asc": coeffs_asc,
                "dt": float(row.get("dt", 0.01)),
                "max_spec_t": max_spec_t,
            }
    return specs


def load_observations_minimal(path: str) -> List[Dict[str, Any]]:
    """
    讀取 observations.jsonl.gz。
    嚴格遵守規定：只取每行的 window_id 與 t，其餘欄位完全忽略不讀取。
    """
    obs_list: List[Dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            # 僅提取 window_id 與 t，其餘欄位絕不觸碰
            obs_list.append({
                "window_id": str(row["window_id"]),
                "t": float(row["t"]),
            })
    return obs_list


# ==============================================================================
# 主流程
# ==============================================================================
def main() -> None:
    if not os.path.exists(SYSTEM_SPEC_PATH):
        raise FileNotFoundError(f"找不到系統規格檔: {SYSTEM_SPEC_PATH}")
    if not os.path.exists(OBSERVATIONS_PATH):
        raise FileNotFoundError(f"找不到觀測窗口檔: {OBSERVATIONS_PATH}")

    print(f"[1/4] 讀取系統規格: {SYSTEM_SPEC_PATH}")
    specs = load_system_specs(SYSTEM_SPEC_PATH)
    print(f"      共載入 {len(specs)} 個系統規格。")

    print(f"[2/4] 讀取觀測窗口 (僅提取 window_id 與 t): {OBSERVATIONS_PATH}")
    observations = load_observations_minimal(OBSERVATIONS_PATH)
    print(f"      共載入 {len(observations)} 筆觀測窗口。")

    # 計算每個系統在 observations 中出現的最大窗口時刻，以決定掃描上限
    max_t_by_sys: Dict[str, float] = {k: v["max_spec_t"] for k, v in specs.items()}
    for obs in observations:
        sys_key = parse_system_key_from_window_id(obs["window_id"])
        if sys_key not in specs:
            raise KeyError(f"window_id '{obs['window_id']}' 對應的系統 '{sys_key}' 不在 system_spec 中")
        if obs["t"] > max_t_by_sys[sys_key]:
            max_t_by_sys[sys_key] = obs["t"]

    print(f"[3/4] 依據熱流閉式解 (beta=0) 掃描並以二分法定位碰撞事件 (IMAG_TOL={IMAG_TOL})...")
    events_by_sys: Dict[str, List[Dict[str, Any]]] = {}
    total_events = 0
    for sys_key, spec in specs.items():
        # 要求 2：掃描上限為 0.06 加上最大窗口時刻再加 0.12
        t_scan_max = 0.06 + max_t_by_sys[sys_key] + 0.12
        sys_events = find_collision_events_for_system(
            coeffs_asc=spec["coeffs_asc"],
            alpha=spec["alpha_signed"],
            t_scan_max=t_scan_max,
            scan_step=SCAN_STEP,
            bisect_iters=BISECT_ITERS,
            imag_tol=IMAG_TOL,
        )
        events_by_sys[sys_key] = sys_events
        total_events += len(sys_events)
    print(f"      共偵測到 {total_events} 個碰撞事件。")

    print(f"[4/4] 標記窗口真值並輸出至 {OUTPUT_LABELS_PATH}...")
    stats = {
        "total_windows": len(observations),
        "pos": 0,
        "amb": 0,
        "neg": 0,
        "tau_next_non_null_count": 0,
        "tau_next_null_count": 0,
        "imag_tol": IMAG_TOL,
        "scan_step": SCAN_STEP,
        "bisect_iters": BISECT_ITERS,
        "pre_event_eps": PRE_EVENT_EPS,
    }
    tau_values: List[float] = []

    with open(OUTPUT_LABELS_PATH, "w", encoding="utf-8") as out_f:
        for obs in observations:
            win_id = obs["window_id"]
            t_win = obs["t"]
            sys_key = parse_system_key_from_window_id(win_id)
            spec = specs[sys_key]
            sys_events = events_by_sys[sys_key]

            # 尋找 t_win 之後的下一個事件 (events 已依 t_c 遞增排序)
            next_event: Optional[Dict[str, Any]] = None
            for ev in sys_events:
                if ev["t_c"] > t_win + FUTURE_EPS:
                    next_event = ev
                    break

            if next_event is None:
                label = "neg"
                tau_next: Optional[float] = None
                true_pairs: Optional[List[List[int]]] = None
                stats["neg"] += 1
                stats["tau_next_null_count"] += 1
            else:
                tau = float(next_event["t_c"] - t_win)
                tau_next = round(tau, 12)
                tau_values.append(tau)
                stats["tau_next_non_null_count"] += 1

                if tau <= POS_THRESHOLD:
                    label = "pos"
                    stats["pos"] += 1
                    # 計算窗口時刻 t_win 的根排序，並對齊碰撞根對索引
                    real_win, all_win = get_roots_at_t(
                        spec["coeffs_asc"], spec["alpha_signed"], t_win, imag_tol=IMAG_TOL
                    )
                    # 若 t_win 比 next_event["t_pre"] 還晚（極端接近碰撞，差距 < 1e-5），
                    # 直接以 t_win 自身實根取間距最小的 m 對
                    if t_win >= next_event["t_pre"]:
                        direct_pairs = select_colliding_pairs_pre_event(real_win, next_event["m_pairs"])
                        true_pairs = [[int(a), int(b)] for (a, b) in direct_pairs]
                    else:
                        true_pairs = map_pairs_to_window_indices(
                            real_roots_pre=next_event["real_pre"],
                            pre_pairs=next_event["pre_pairs"],
                            all_roots_at_window=all_win,
                            num_real_at_window=len(real_win),
                        )
                elif tau <= AMB_THRESHOLD:
                    label = "amb"
                    true_pairs = None
                    stats["amb"] += 1
                else:
                    label = "neg"
                    true_pairs = None
                    stats["neg"] += 1

            record = {
                "window_id": win_id,
                "label": label,
                "tau_next": tau_next,
                "true_pairs": true_pairs,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    if tau_values:
        tau_arr = np.array(tau_values, dtype=np.float64)
        stats["tau_next_summary"] = {
            "min": float(np.min(tau_arr)),
            "median": float(np.median(tau_arr)),
            "mean": float(np.mean(tau_arr)),
            "max": float(np.max(tau_arr)),
        }
    else:
        stats["tau_next_summary"] = None

    with open(OUTPUT_SUMMARY_PATH, "w", encoding="utf-8") as sum_f:
        json.dump(stats, sum_f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("獨立標記完成！統計摘要如下：")
    print("=" * 60)
    print(f"總窗口數 (total_windows) : {stats['total_windows']}")
    print(f"  - pos (tau <= 0.06)    : {stats['pos']}")
    print(f"  - amb (0.06 < tau <= 0.12): {stats['amb']}")
    print(f"  - neg (tau > 0.12 或無): {stats['neg']}")
    print(f"  - tau_next 非空數量    : {stats['tau_next_non_null_count']}")
    print(f"  - tau_next 為 null 數量: {stats['tau_next_null_count']}")
    print(f"參數記錄: IMAG_TOL={IMAG_TOL}, SCAN_STEP={SCAN_STEP}, BISECT_ITERS={BISECT_ITERS}")
    print(f"輸出檔案: {OUTPUT_LABELS_PATH}, {OUTPUT_SUMMARY_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
