from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.signal import welch


def configure_plot_style():
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        pass

    available_fonts = {f.name for f in font_manager.fontManager.ttflist}
    chosen_fonts = [name for name in ["Microsoft YaHei", "SimHei", "SimSun"] if name in available_fonts]
    if chosen_fonts:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = chosen_fonts + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140


configure_plot_style()
mne.set_log_level("WARNING")

ROOT = Path(r"E:\1-EI会议论文")
DATA_ROOT = ROOT / "数据集-think-out-loud"
OUT_ROOT = ROOT / "dataset_understanding"
FULL_ROOT = OUT_ROOT / "02_full_dataset_labels"
SIGNAL_ROOT = OUT_ROOT / "03_signal_analysis"

FULL_TABLE_DIR = FULL_ROOT / "tables"
FULL_FIG_DIR = FULL_ROOT / "figures"
SIGNAL_TABLE_DIR = SIGNAL_ROOT / "tables"
SIGNAL_FIG_DIR = SIGNAL_ROOT / "figures"

for path in [FULL_TABLE_DIR, FULL_FIG_DIR, SIGNAL_TABLE_DIR, SIGNAL_FIG_DIR]:
    path.mkdir(parents=True, exist_ok=True)

CLASS_MAP = {0: "Up", 1: "Down", 2: "Right", 3: "Left"}
CONDITION_MAP = {0: "Pronounced", 1: "Inner", 2: "Visualized"}
CLASS_ORDER = ["Up", "Down", "Right", "Left"]
CONDITION_ORDER = ["Pronounced", "Inner", "Visualized"]


def load_events(events_path: Path) -> pd.DataFrame:
    events = np.load(events_path, allow_pickle=True)
    df = pd.DataFrame(events, columns=["time_index", "class_id", "condition_id", "session_id"])
    df["class_name"] = df["class_id"].map(CLASS_MAP)
    df["condition_name"] = df["condition_id"].map(CONDITION_MAP)
    return df


def discover_sessions():
    rows = []
    for subject_dir in sorted((DATA_ROOT / "derivatives").glob("sub-*")):
        for session_dir in sorted(subject_dir.glob("ses-*")):
            subject = subject_dir.name
            session = session_dir.name
            events_path = session_dir / f"{subject}_{session}_events.dat"
            eeg_path = session_dir / f"{subject}_{session}_eeg-epo.fif"
            if events_path.exists() and eeg_path.exists():
                rows.append({"subject": subject, "session": session, "events_path": events_path, "eeg_path": eeg_path})
    return pd.DataFrame(rows)


def build_trial_table(session_df: pd.DataFrame) -> pd.DataFrame:
    dfs = []
    for row in session_df.itertuples(index=False):
        df = load_events(row.events_path)
        df["subject"] = row.subject
        df["session"] = row.session
        df["trial_in_session"] = np.arange(1, len(df) + 1)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def plot_heatmap(df: pd.DataFrame, title: str, save_path: Path, cmap: str = "Blues"):
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    im = ax.imshow(df.to_numpy(), aspect="auto", cmap=cmap)
    ax.set_title(title)
    ax.set_xticks(np.arange(df.shape[1]))
    ax.set_xticklabels(df.columns)
    ax.set_yticks(np.arange(df.shape[0]))
    ax.set_yticklabels(df.index)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            ax.text(j, i, int(df.iloc[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def save_full_dataset_outputs(trials_df: pd.DataFrame):
    trials_df.to_csv(FULL_TABLE_DIR / "01_all_trials_labels.csv", index=False, encoding="utf-8-sig")

    subject_session_summary = (
        trials_df.groupby(["subject", "session"])
        .agg(n_trials=("trial_in_session", "count"), n_classes=("class_name", "nunique"), n_conditions=("condition_name", "nunique"))
        .reset_index()
    )
    subject_session_summary.to_csv(FULL_TABLE_DIR / "02_subject_session_summary.csv", index=False, encoding="utf-8-sig")

    subject_class = trials_df.groupby(["subject", "class_name"]).size().unstack(fill_value=0).reindex(columns=CLASS_ORDER).sort_index()
    subject_class.to_csv(FULL_TABLE_DIR / "03_subject_class_counts.csv", encoding="utf-8-sig")

    subject_condition = trials_df.groupby(["subject", "condition_name"]).size().unstack(fill_value=0).reindex(columns=CONDITION_ORDER).sort_index()
    subject_condition.to_csv(FULL_TABLE_DIR / "04_subject_condition_counts.csv", encoding="utf-8-sig")

    pd.DataFrame(
        {"class_name": CLASS_ORDER, "count": trials_df["class_name"].value_counts().reindex(CLASS_ORDER).values}
    ).to_csv(FULL_TABLE_DIR / "05_overall_class_counts.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        {"condition_name": CONDITION_ORDER, "count": trials_df["condition_name"].value_counts().reindex(CONDITION_ORDER).values}
    ).to_csv(FULL_TABLE_DIR / "06_overall_condition_counts.csv", index=False, encoding="utf-8-sig")

    class_counts = trials_df["class_name"].value_counts().reindex(CLASS_ORDER)
    condition_counts = trials_df["condition_name"].value_counts().reindex(CONDITION_ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    bars = axes[0].bar(class_counts.index, class_counts.values, color=["#4e79a7", "#f28e2b", "#59a14f", "#e15759"])
    axes[0].set_title("全数据集四个方向类别分布")
    axes[0].set_ylabel("试次数")
    for bar in bars:
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10, f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=8)
    bars = axes[1].bar(condition_counts.index, condition_counts.values, color=["#76b7b2", "#edc948", "#b07aa1"])
    axes[1].set_title("全数据集三种条件分布")
    for bar in bars:
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10, f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Thinking Out Loud 全数据集标签概览")
    fig.tight_layout()
    fig.savefig(FULL_FIG_DIR / "01_overall_label_distributions.png", bbox_inches="tight")
    plt.close(fig)

    subject_session = trials_df.groupby(["subject", "session"]).size().unstack(fill_value=0).sort_index()
    plot_heatmap(subject_session, "每个受试者在各个 session 中的 trial 数", FULL_FIG_DIR / "02_subject_session_trials_heatmap.png")
    plot_heatmap(subject_class, "每个受试者的四个方向类别 trial 数", FULL_FIG_DIR / "03_subject_class_heatmap.png")
    plot_heatmap(subject_condition, "每个受试者的三种条件 trial 数", FULL_FIG_DIR / "04_subject_condition_heatmap.png")


def accumulate_signal_statistics(session_df: pd.DataFrame):
    gfp_sum = {name: None for name in CONDITION_ORDER}
    gfp_count = {name: 0 for name in CONDITION_ORDER}
    inner_class_gfp_sum = {name: None for name in CLASS_ORDER}
    inner_class_gfp_count = {name: 0 for name in CLASS_ORDER}
    psd_sum = {name: None for name in CONDITION_ORDER}
    psd_count = {name: 0 for name in CONDITION_ORDER}
    freqs = None
    times = None

    for row in session_df.itertuples(index=False):
        events_df = load_events(row.events_path)
        epochs = mne.read_epochs(row.eeg_path, preload=False, verbose="ERROR")
        data = epochs.get_data(copy=False)
        times = epochs.times

        for condition in CONDITION_ORDER:
            mask = (events_df["condition_name"] == condition).to_numpy()
            if not np.any(mask):
                continue
            cond_data = data[mask]
            gfp_trials = np.std(cond_data, axis=1) * 1e6
            gfp_sum[condition] = gfp_trials.sum(axis=0) if gfp_sum[condition] is None else gfp_sum[condition] + gfp_trials.sum(axis=0)
            gfp_count[condition] += cond_data.shape[0]

            freqs_tmp, psd = welch(cond_data, fs=epochs.info["sfreq"], nperseg=min(256, cond_data.shape[-1]), axis=-1)
            psd_mean = psd.mean(axis=(0, 1))
            psd_sum[condition] = psd_mean * cond_data.shape[0] if psd_sum[condition] is None else psd_sum[condition] + psd_mean * cond_data.shape[0]
            psd_count[condition] += cond_data.shape[0]
            freqs = freqs_tmp

        inner_mask = (events_df["condition_name"] == "Inner").to_numpy()
        inner_events = events_df[inner_mask].reset_index(drop=True)
        inner_data = data[inner_mask]
        for class_name in CLASS_ORDER:
            class_mask = (inner_events["class_name"] == class_name).to_numpy()
            if not np.any(class_mask):
                continue
            class_data = inner_data[class_mask]
            gfp_trials = np.std(class_data, axis=1) * 1e6
            inner_class_gfp_sum[class_name] = gfp_trials.sum(axis=0) if inner_class_gfp_sum[class_name] is None else inner_class_gfp_sum[class_name] + gfp_trials.sum(axis=0)
            inner_class_gfp_count[class_name] += class_data.shape[0]

    return {"times": times, "freqs": freqs, "gfp_sum": gfp_sum, "gfp_count": gfp_count, "inner_class_gfp_sum": inner_class_gfp_sum, "inner_class_gfp_count": inner_class_gfp_count, "psd_sum": psd_sum, "psd_count": psd_count}


def save_signal_outputs(stats: dict):
    times = stats["times"]
    freqs = stats["freqs"]
    colors = {"Pronounced": "#76b7b2", "Inner": "#edc948", "Visualized": "#b07aa1"}

    gfp_rows = []
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    for condition in CONDITION_ORDER:
        gfp = stats["gfp_sum"][condition] / stats["gfp_count"][condition]
        peak_idx = int(np.argmax(gfp))
        gfp_rows.append({"condition": condition, "n_trials": stats["gfp_count"][condition], "peak_gfp_uv": float(gfp[peak_idx]), "peak_time_s": float(times[peak_idx])})
        ax.plot(times, gfp, linewidth=2.0, label=condition, color=colors[condition])
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("全数据集：三种条件下的平均全局场强变化")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("GFP (uV)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(SIGNAL_FIG_DIR / "01_all_conditions_gfp.png", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(gfp_rows).to_csv(SIGNAL_TABLE_DIR / "01_condition_gfp_summary.csv", index=False, encoding="utf-8-sig")

    class_rows = []
    class_colors = {"Up": "#4e79a7", "Down": "#f28e2b", "Right": "#59a14f", "Left": "#e15759"}
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    for class_name in CLASS_ORDER:
        gfp = stats["inner_class_gfp_sum"][class_name] / stats["inner_class_gfp_count"][class_name]
        peak_idx = int(np.argmax(gfp))
        class_rows.append({"class_name": class_name, "n_trials": stats["inner_class_gfp_count"][class_name], "peak_gfp_uv": float(gfp[peak_idx]), "peak_time_s": float(times[peak_idx])})
        ax.plot(times, gfp, linewidth=2.0, label=class_name, color=class_colors[class_name])
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("仅 Inner 条件：四个方向类别的平均全局场强变化")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("GFP (uV)")
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(SIGNAL_FIG_DIR / "02_inner_classes_gfp.png", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(class_rows).to_csv(SIGNAL_TABLE_DIR / "02_inner_class_gfp_summary.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    for condition in CONDITION_ORDER:
        psd = stats["psd_sum"][condition] / stats["psd_count"][condition]
        mask = (freqs >= 1) & (freqs <= 45)
        ax.plot(freqs[mask], 10 * np.log10(psd[mask]), linewidth=2.0, label=condition, color=colors[condition])
    ax.set_title("全数据集：三种条件下的平均功率谱密度")
    ax.set_xlabel("频率 (Hz)")
    ax.set_ylabel("功率谱密度 (dB)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(SIGNAL_FIG_DIR / "03_all_conditions_psd.png", bbox_inches="tight")
    plt.close(fig)

    psd_table = pd.DataFrame({"frequency_hz": freqs})
    for condition in CONDITION_ORDER:
        psd_table[f"{condition}_psd"] = stats["psd_sum"][condition] / stats["psd_count"][condition]
    psd_table.to_csv(SIGNAL_TABLE_DIR / "03_condition_psd_curves.csv", index=False, encoding="utf-8-sig")


def main():
    session_df = discover_sessions()
    trials_df = build_trial_table(session_df)
    save_full_dataset_outputs(trials_df)
    stats = accumulate_signal_statistics(session_df)
    save_signal_outputs(stats)
    print("已生成 02_full_dataset_labels 和 03_signal_analysis")


if __name__ == "__main__":
    main()
