import numpy as np
import pandas as pd
import pickle
from tqdm import tqdm
import os

# ---------- User config ----------
CSV_PATH = "synthetic_battery_data_Final.csv"

# Binning config
SOC_BINS = 10
HOUR_BINS = 24
PRICE_BINS = 3
CARBON_BINS = 3
NETLOAD_BINS = 4

# Reward weights
W_ECON = 0.5
W_CARBON = 0.3
W_DEGRADE = 0.2

# Cost factors
SOCIAL_COST_OF_CARBON_PER_G = 0.00005
DEGRADATION_COST_PER_KWH = 0.05

# Q-Learning hyperparams
ALPHA = 0.1
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.9995
NUM_EPISODES = 50   # Set smaller first for testing

TIMESTEP_MIN = 5.0
def load_and_preprocess(csv_path):
    df = pd.read_csv(csv_path)

    # ensure expected columns
    expected = [
        'timestamp','load_kw','solar_kw','price_usd_per_kwh',
        'carbon_intensity_g_per_kwh','battery_capacity_kwh',
        'max_charge_discharge_rate_kw','efficiency','initial_soc_percent'
    ]
    for c in expected:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")

    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    df['date'] = df['timestamp'].dt.date
    df['hour'] = df['timestamp'].dt.hour
    df['net_load_kw'] = df['load_kw'] - df['solar_kw']

    battery_capacity_kwh = float(df['battery_capacity_kwh'].iloc[0])
    max_rate_kw = float(df['max_charge_discharge_rate_kw'].iloc[0])
    efficiency = float(df['efficiency'].iloc[0])

    return df, battery_capacity_kwh, max_rate_kw, efficiency

df, bat_cap_kwh, max_rate_kw, eff = load_and_preprocess(CSV_PATH)
df.head()
def build_bins(df):
    return {
        'price_q25': df['price_usd_per_kwh'].quantile(0.25),
        'price_q75': df['price_usd_per_kwh'].quantile(0.75),

        'carbon_q25': df['carbon_intensity_g_per_kwh'].quantile(0.25),
        'carbon_q75': df['carbon_intensity_g_per_kwh'].quantile(0.75),

        'net_q25': df['net_load_kw'].quantile(0.25),
        'net_q50': df['net_load_kw'].quantile(0.50),
        'net_q75': df['net_load_kw'].quantile(0.75),
    }

bins = build_bins(df)
bins
def soc_to_bin(soc_percent):
    return int(np.clip(soc_percent // (100 / SOC_BINS), 0, SOC_BINS - 1))

def price_to_bin(p, bins):
    if p < bins['price_q25']: return 0
    if p <= bins['price_q75']: return 1
    return 2

def carbon_to_bin(c, bins):
    if c < bins['carbon_q25']: return 0
    if c <= bins['carbon_q75']: return 1
    return 2

def netload_to_bin(nl, bins):
    if nl < bins['net_q25']: return 0
    if nl < bins['net_q50']: return 1
    if nl < bins['net_q75']: return 2
    return 3

def state_to_index(soc_bin, hour_bin, price_bin, carbon_bin, net_bin):
    idx = soc_bin
    idx = idx * HOUR_BINS + hour_bin
    idx = idx * PRICE_BINS + price_bin
    idx = idx * CARBON_BINS + carbon_bin
    idx = idx * NETLOAD_BINS + net_bin
    return idx

def index_space_size():
    return SOC_BINS * HOUR_BINS * PRICE_BINS * CARBON_BINS * NETLOAD_BINS
def init_q_table(n_actions):
    return np.zeros((index_space_size(), n_actions))

actions_kw = np.array([
    -max_rate_kw, 
    -max_rate_kw / 2,
    0.0,
    max_rate_kw / 2,
    max_rate_kw
])

n_actions = len(actions_kw)

q_table = init_q_table(n_actions)

q_table.shape
def reward_function(action_kw, price, carbon, efficiency, dt_min):

    dt_hr = dt_min / 60
    energy_kwh = action_kw * dt_hr

    eff_factor = (
        efficiency if energy_kwh > 0 
        else (1 / efficiency if energy_kwh < 0 else 1)
    )

    energy_grid = energy_kwh * eff_factor

    economic = energy_grid * price
    carbon_cost = energy_grid * carbon * SOCIAL_COST_OF_CARBON_PER_G
    degrad = abs(energy_kwh) * DEGRADATION_COST_PER_KWH

    total = W_ECON*economic + W_CARBON*carbon_cost + W_DEGRADE*degrad

    return -total  # maximize reward = minimize cost
def train_q_learning(df, bat_cap, max_rate, eff, bins):
    q = init_q_table(n_actions)

    epsilon = EPS_START
    dates = df['date'].unique()

    for ep in tqdm(range(NUM_EPISODES), desc="Training"):
        np.random.shuffle(dates)

        for d in dates:
            day = df[df['date'] == d].reset_index(drop=True)

            soc = day['initial_soc_percent'].iloc[0] / 100
            stored_kwh = soc * bat_cap

            for i, row in day.iterrows():
                soc_bin = soc_to_bin(soc*100)
                hour_bin = int(row['hour'])
                p_bin = price_to_bin(row['price_usd_per_kwh'], bins)
                c_bin = carbon_to_bin(row['carbon_intensity_g_per_kwh'], bins)
                nl_bin = netload_to_bin(row['net_load_kw'], bins)

                s_idx = state_to_index(soc_bin, hour_bin, p_bin, c_bin, nl_bin)

                # ε-greedy
                if np.random.rand() < epsilon:
                    a = np.random.randint(n_actions)
                else:
                    a = np.argmax(q[s_idx])

                act = actions_kw[a]
                dt_hr = TIMESTEP_MIN / 60
                energy = act * dt_hr

                if energy > 0:
                    delta = energy * eff
                else:
                    delta = energy / eff

                new_stored = np.clip(stored_kwh + delta, 0, bat_cap)
                new_soc = new_stored / bat_cap

                # reward
                r = reward_function(
                    act,
                    row['price_usd_per_kwh'],
                    row['carbon_intensity_g_per_kwh'],
                    eff,
                    TIMESTEP_MIN
                )

                # next-state
                if i+1 < len(day):
                    nr = day.iloc[i+1]
                else:
                    nr = row

                ns_idx = state_to_index(
                    soc_to_bin(new_soc*100),
                    int(nr['hour']),
                    price_to_bin(nr['price_usd_per_kwh'], bins),
                    carbon_to_bin(nr['carbon_intensity_g_per_kwh'], bins),
                    netload_to_bin(nr['net_load_kw'], bins)
                )

                # Q-update
                q[s_idx, a] = (1-ALPHA)*q[s_idx,a] + ALPHA*(r + GAMMA*np.max(q[ns_idx]))

                soc = new_soc
                stored_kwh = new_stored

        epsilon = max(EPS_END, epsilon * EPS_DECAY)

    return q

q_table = train_q_learning(df, bat_cap_kwh, max_rate_kw, eff, bins)
print("Training complete.")
with open("q_table.pkl", "wb") as f:
    pickle.dump(q_table, f)

print("Saved q_table.pkl")
def evaluate(df, q, bat_cap, eff, actions_kw, bins):
    stored = df['initial_soc_percent'].iloc[0] / 100 * bat_cap
    soc = stored / bat_cap

    agent_cost = 0

    for i, row in df.iterrows():
        s_idx = state_to_index(
            soc_to_bin(soc*100),
            int(row['hour']),
            price_to_bin(row['price_usd_per_kwh'], bins),
            carbon_to_bin(row['carbon_intensity_g_per_kwh'], bins),
            netload_to_bin(row['net_load_kw'], bins)
        )

        a = np.argmax(q[s_idx])
        act = actions_kw[a]

        dt_hr = TIMESTEP_MIN / 60
        energy = act * dt_hr
        eff_factor = eff if energy > 0 else (1/eff if energy < 0 else 1)
        energy_grid = energy * eff_factor

        econ = energy_grid * row['price_usd_per_kwh']
        carb = energy_grid * row['carbon_intensity_g_per_kwh'] * SOCIAL_COST_OF_CARBON_PER_G
        degrad = abs(energy) * DEGRADATION_COST_PER_KWH

        agent_cost += W_ECON*econ + W_CARBON*carb + W_DEGRADE*degrad

        delta = energy * eff_factor
        stored = np.clip(stored + delta, 0, bat_cap)
        soc = stored / bat_cap

    return agent_cost

final_cost = evaluate(df, q_table, bat_cap_kwh, eff, actions_kw, bins)
print("Final weighted cost:", final_cost)
def evaluate_real_costs(df, q_table, bat_cap, eff, actions_kw, bins):
    """
    Evaluates the real-world cost of the trained Q-learning agent AND
    compares it with a realistic baseline (no battery usage).

    Baseline logic:
        - Battery stays completely idle.
        - Solar supplies load first.
        - Remaining load comes from the grid.
        - No battery degradation cost for baseline.
    """

    # ---------- INITIAL BATTERY STATE ----------
    stored = df['initial_soc_percent'].iloc[0] / 100 * bat_cap
    soc = stored / bat_cap

    # ---------- AGENT COST TOTALS ----------
    econ_total = 0
    carbon_g_total = 0
    carbon_dollar_total = 0
    degrad_total = 0

    # ---------- BASELINE TOTALS ----------
    baseline_econ_total = 0
    baseline_carbon_g_total = 0

    # Each timestep
    dt_hr = TIMESTEP_MIN / 60.0

    for i, row in df.iterrows():

        # ============================================================
        #                    Q-LEARNING AGENT ACTION
        # ============================================================

        # Convert current situation to state index
        s_idx = state_to_index(
            soc_to_bin(soc * 100),
            int(row['hour']),
            price_to_bin(row['price_usd_per_kwh'], bins),
            carbon_to_bin(row['carbon_intensity_g_per_kwh'], bins),
            netload_to_bin(row['net_load_kw'], bins)
        )

        # Best learned action
        a = np.argmax(q_table[s_idx])
        act = actions_kw[a]

        # Energy moved by the chosen action
        energy = act * dt_hr

        # Charging/discharging efficiency adjustment
        eff_factor = eff if energy > 0 else (1/eff if energy < 0 else 1)
        energy_grid = energy * eff_factor     # Energy taken from or given to grid

        # -------- Agent Economic Cost ($) --------
        econ_cost = energy_grid * row['price_usd_per_kwh']
        econ_total += econ_cost

        # -------- Agent Carbon Cost --------
        carbon_g = energy_grid * row['carbon_intensity_g_per_kwh']
        carbon_g_total += carbon_g

        carbon_dollar = carbon_g * SOCIAL_COST_OF_CARBON_PER_G
        carbon_dollar_total += carbon_dollar

        # -------- Agent Battery Degradation --------
        degrad = abs(energy) * DEGRADATION_COST_PER_KWH
        degrad_total += degrad

        # -------- Update Battery State --------
        delta = energy * eff_factor
        stored = np.clip(stored + delta, 0, bat_cap)
        soc = stored / bat_cap

        # ============================================================
        #                       BASELINE (NO BATTERY)
        # ============================================================

        # Load - solar = net demand from grid
        net_load = row['load_kw'] - row['solar_kw']

        if net_load < 0:
            net_load = 0    # extra solar is wasted for baseline, no storage

        grid_energy_baseline = net_load * dt_hr

        baseline_econ_total += grid_energy_baseline * row['price_usd_per_kwh']
        baseline_carbon_g_total += grid_energy_baseline * row['carbon_intensity_g_per_kwh']

    # ---------- OUTPUT SUMMARY ----------
    results = {
        "economic_cost_$": econ_total,
        "carbon_grams": carbon_g_total,
        "carbon_kg": carbon_g_total / 1000,
        "carbon_cost_$": carbon_dollar_total,
        "degradation_cost_$": degrad_total,

        "total_agent_cost_$": econ_total + carbon_dollar_total + degrad_total,

        # ---------- BASELINE ----------
        "baseline_cost_$": baseline_econ_total +
                           baseline_carbon_g_total * SOCIAL_COST_OF_CARBON_PER_G,

        # Savings = Baseline cost - AI cost
        "savings_vs_baseline_$":
            (baseline_econ_total +
             baseline_carbon_g_total * SOCIAL_COST_OF_CARBON_PER_G)
            - (econ_total + carbon_dollar_total + degrad_total)
    }

    return results
results = evaluate_real_costs(df, q_table, bat_cap_kwh, eff, actions_kw, bins)
results
print("===== REAL COST BREAKDOWN =====")
print(f"Economic Cost (grid $ impact):      {results['economic_cost_$']:.4f} $")
print(f"Carbon Impact:                      {results['carbon_grams']:.2f} g ({results['carbon_kg']:.4f} kg)")
print(f"Carbon cost converted to $:         {results['carbon_cost_$']:.4f} $")
print(f"Battery Degradation Cost:           {results['degradation_cost_$']:.4f} $")
print("---------------------------------------")
print(f"TOTAL Combined Real-World Cost:     {results['total_agent_cost_$']:.4f} $")
print(f"Baseline Cost (no battery use):     {results['baseline_cost_$']:.4f} $")
print(f"SAVINGS vs Baseline:                {results['savings_vs_baseline_$']:.4f} $")
import matplotlib.pyplot as plt

def plot_soc(df, q_table, bat_cap, eff, actions_kw, bins):

    soc_list = []
    stored = df['initial_soc_percent'].iloc[0] / 100 * bat_cap
    soc = stored / bat_cap

    for i, row in df.iterrows():
        soc_list.append(soc * 100)

        s_idx = state_to_index(
            soc_to_bin(soc*100),
            int(row['hour']),
            price_to_bin(row['price_usd_per_kwh'], bins),
            carbon_to_bin(row['carbon_intensity_g_per_kwh'], bins),
            netload_to_bin(row['net_load_kw'], bins)
        )

        a = np.argmax(q_table[s_idx])
        act = actions_kw[a]
        dt_hr = TIMESTEP_MIN / 60
        energy = act * dt_hr

        eff_factor = eff if energy > 0 else (1/eff if energy < 0 else 1)
        stored = np.clip(stored + energy * eff_factor, 0, bat_cap)
        soc = stored / bat_cap

    plt.figure(figsize=(12,4))
    plt.plot(soc_list)
    plt.title("SOC (%) over time using learned policy")
    plt.xlabel("Timestep")
    plt.ylabel("SOC (%)")
    plt.grid(True)
    plt.show()

plot_soc(df, q_table, bat_cap_kwh, eff, actions_kw, bins)
def explain_agent_decisions(df, q_table, bat_cap, eff, actions_kw, bins, steps=30):
    """
    steps = number of rows to explain (default 30 for readability)
    """
    stored = df['initial_soc_percent'].iloc[0] / 100 * bat_cap
    soc = stored / bat_cap

    explanations = []

    for i, row in df.head(steps).iterrows():

        # --- Build State ---
        soc_bin = soc_to_bin(soc * 100)
        hour_bin = row['hour']
        price_bin = price_to_bin(row['price_usd_per_kwh'], bins)
        carbon_bin = carbon_to_bin(row['carbon_intensity_g_per_kwh'], bins)
        net_bin = netload_to_bin(row['net_load_kw'], bins)

        state_idx = state_to_index(soc_bin, hour_bin, price_bin, carbon_bin, net_bin)

        # --- Agent's Action ---
        action_id = np.argmax(q_table[state_idx])
        action_kw = actions_kw[action_id]

        # Explain action in words
        action_text = {
            0: "Max Discharge (–5 kW)",
            1: "Half Discharge (–2.5 kW)",
            2: "Idle (0 kW)",
            3: "Half Charge (+2.5 kW)",
            4: "Max Charge (+5 kW)"
        }[action_id]

        # --- Human-friendly state labels ---
        price_label = ["Low", "Medium", "High"][price_bin]
        carbon_label = ["Low", "Medium", "High"][carbon_bin]
        net_label = ["Surplus", "Balanced", "Deficit", "High Deficit"][net_bin]

        # --- Build explanation text ---
        explanation = {
            "timestamp": row['timestamp'],
            "SOC_%": round(soc * 100, 2),
            "price_bin": price_label,
            "carbon_bin": carbon_label,
            "netload_bin": net_label,
            "agent_action": action_text
        }

        explanations.append(explanation)

        # --- Update SOC for next step ---
        dt_hr = TIMESTEP_MIN / 60
        energy = action_kw * dt_hr

        eff_factor = eff if energy > 0 else (1/eff if energy < 0 else 1)
        stored = np.clip(stored + energy * eff_factor, 0, bat_cap)
        soc = stored / bat_cap

    return pd.DataFrame(explanations)

# RUN IT
decision_df = explain_agent_decisions(df, q_table, bat_cap_kwh, eff, actions_kw, bins, steps=len(df))
decision_df
# Save the detailed decision explanations to CSV
output_path = "agent_decision_explanations.csv"
decision_df.to_csv(output_path, index=False)

print("Saved agent decision explanations to:", output_path)

