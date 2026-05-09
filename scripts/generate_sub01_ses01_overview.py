from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib import font_manager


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
OUT_ROOT = ROOT / "dataset_understanding" / "01_sample_session"
TABLE_DIR = OUT_ROOT / "tables"
FIG_DIR = OUT_ROOT / "figures"

for path in [TABLE_DIR, FIG_DIR]:
    path.mkdir(parents=True, exist_ok=True)

SUBJECT = "sub-01"
SESSION = "ses-01"

raw_bdf = DATA_ROOT / SUBJECT / SESSION / "eeg" / f"{SUBJECT}_{SESSION}_task-innerspeech_eeg.bdf"
eeg_fif = DATA_ROOT / "derivatives" / SUBJECT / SESSION / f"{SUBJECT}_{SESSION}_eeg-epo.fif"
events_file = DATA_ROOT / "derivatives" / SUBJECT / SESSION / f"{SUBJECT}_{SESSION}_events.dat"
report_file = DATA_ROOT / "derivatives" / SUBJECT / SESSION / f"{SUBJECT}_{SESSION}_report.pkl"


def load_events():
    events = np.load(events_file, allow_pickle=True)
    events_df = pd.DataFrame(events, columns=["time_index", "class_id", "condition_id", "session_id"])
    class_map = {0: "Up", 1: "Down", 2: "Right", 3: "Left"}
    condition_map = {0: "Pronounced", 1: "Inner", 2: "Visualized"}
    events_df["class_name"] = events_df["class_id"].map(class_map)
    events_df["condition_name"] = events_df["condition_id"].map(condition_map)
    return events_df


def save_summary_tables(raw, epochs, events_df, report):
    ch_type_counts = {}
    for ch_type in raw.get_channel_types():
        ch_type_counts[ch_type] = ch_type_counts.get(ch_type, 0) + 1

    summary_df = pd.DataFrame(
        [
            {"section": "raw_bdf", "field": "file", "value": raw_bdf.name},
            {"section": "raw_bdf", "field": "size_mb", "value": round(raw_bdf.stat().st_size / 1024 / 1024, 2)},
            {"section": "raw_bdf", "field": "type", "value": type(raw).__name__},
            {"section": "raw_bdf", "field": "n_channels", "value": len(raw.ch_names)},
            {"section": "raw_bdf", "field": "sfreq_hz", "value": raw.info["sfreq"]},
            {"section": "raw_bdf", "field": "duration_sec", "value": round(raw.n_times / raw.info["sfreq"], 2)},
            {"section": "raw_bdf", "field": "channel_types", "value": str(ch_type_counts)},
            {"section": "epochs_fif", "field": "file", "value": eeg_fif.name},
            {"section": "epochs_fif", "field": "size_mb", "value": round(eeg_fif.stat().st_size / 1024 / 1024, 2)},
            {"section": "epochs_fif", "field": "shape", "value": str(tuple(epochs.get_data(copy=False).shape))},
            {"section": "epochs_fif", "field": "n_epochs", "value": len(epochs)},
            {"section": "epochs_fif", "field": "n_channels", "value": len(epochs.ch_names)},
            {"section": "epochs_fif", "field": "sfreq_hz", "value": epochs.info["sfreq"]},
            {"section": "epochs_fif", "field": "tmin_sec", "value": epochs.tmin},
            {"section": "epochs_fif", "field": "tmax_sec", "value": epochs.tmax},
        ]
    )
    summary_df.to_csv(TABLE_DIR / "sample_session_summary.csv", index=False, encoding="utf-8-sig")
    events_df.to_csv(TABLE_DIR / "sample_session_events.csv", index=False, encoding="utf-8-sig")

    report_rows = []
    for key, value in report.items():
        if isinstance(value, np.ndarray):
            value_repr = np.array2string(value, precision=4, separator=", ")
        else:
            value_repr = str(value)
        report_rows.append({"field": key, "value": value_repr})
    pd.DataFrame(report_rows).to_csv(TABLE_DIR / "sample_session_report.csv", index=False, encoding="utf-8-sig")


def plot_distributions(events_df):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    class_order = ["Up", "Down", "Right", "Left"]
    cond_order = ["Pronounced", "Inner", "Visualized"]
    class_counts = events_df["class_name"].value_counts().reindex(class_order)
    cond_counts = events_df["condition_name"].value_counts().reindex(cond_order)

    bars = axes[0].bar(class_counts.index, class_counts.values, color=["#4e79a7", "#f28e2b", "#59a14f", "#e15759"])
    axes[0].set_title("四个方向类别的试次数")
    axes[0].set_ylabel("试次数")
    for bar in bars:
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=9)

    bars = axes[1].bar(cond_counts.index, cond_counts.values, color=["#76b7b2", "#edc948", "#b07aa1"])
    axes[1].set_title("三种条件的试次数")
    for bar in bars:
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("样例 session：标签分布概览")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_label_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_raw_segment(raw, events_df):
    first_event_sec = float(events_df.iloc[0]["time_index"]) / raw.info["sfreq"]
    start = max(first_event_sec - 1.0, 0.0)
    stop = start + 4.0

    channel_names = ["A1", "A2", "A3", "A4", "EXG7", "EXG8"]
    picks = [raw.ch_names.index(ch) for ch in channel_names]
    data, times = raw.get_data(picks=picks, start=int(start * raw.info["sfreq"]), stop=int(stop * raw.info["sfreq"]), return_times=True)

    fig, axes = plt.subplots(len(channel_names), 1, figsize=(10.5, 7.4), sharex=True)
    for idx, ch_name in enumerate(channel_names):
        axes[idx].plot(times, data[idx] * 1e6, linewidth=0.9, color="#2c7fb8")
        axes[idx].set_ylabel(ch_name)
    axes[-1].set_xlabel("时间 (s)")
    fig.suptitle("原始 BDF 中首个已标注 trial 附近的连续信号片段")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_raw_bdf_segment.png", bbox_inches="tight")
    plt.close(fig)


def plot_trial_heatmap(epochs):
    data = epochs.get_data(copy=False)
    trial = data[0, :16, :]
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    im = ax.imshow(trial, aspect="auto", origin="lower", cmap="RdBu_r")
    ax.set_title("处理后 EEG：第 1 个 trial 的前 16 个通道热图")
    ax.set_xlabel("时间点")
    ax.set_ylabel("通道索引")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("幅值 (V)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_trial_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_condition_gfp(epochs, events_df):
    data = epochs.get_data(copy=False)
    times = epochs.times
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    colors = {"Pronounced": "#76b7b2", "Inner": "#edc948", "Visualized": "#b07aa1"}
    for condition in ["Pronounced", "Inner", "Visualized"]:
        mask = (events_df["condition_name"] == condition).to_numpy()
        cond_data = data[mask]
        gfp = np.std(cond_data, axis=1).mean(axis=0) * 1e6
        ax.plot(times, gfp, linewidth=2.0, label=condition, color=colors[condition])

    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("处理后 EEG：三种条件下的平均全局场强变化")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("GFP (uV)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_condition_gfp.png", bbox_inches="tight")
    plt.close(fig)


def main():
    raw = mne.io.read_raw_bdf(raw_bdf, preload=False, verbose="ERROR")
    epochs = mne.read_epochs(eeg_fif, preload=False, verbose="ERROR")
    with open(report_file, "rb") as handle:
        report = pickle.load(handle)
    events_df = load_events()

    save_summary_tables(raw, epochs, events_df, report)
    plot_distributions(events_df)
    plot_raw_segment(raw, events_df)
    plot_trial_heatmap(epochs)
    plot_condition_gfp(epochs, events_df)
    print("已生成 01_sample_session")


if __name__ == "__main__":
    main()
