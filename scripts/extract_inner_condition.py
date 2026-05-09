from pathlib import Path

import mne
import numpy as np
import pandas as pd


ROOT = Path(r"E:\1-EI会议论文")
DATA_ROOT = ROOT / "数据集-think-out-loud"
OUT_ROOT = ROOT / "dataset_understanding" / "04_inner_condition"
TABLE_DIR = OUT_ROOT / "tables"

TABLE_DIR.mkdir(parents=True, exist_ok=True)

CLASS_MAP = {0: "Up", 1: "Down", 2: "Right", 3: "Left"}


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


def main():
    session_df = discover_sessions()
    summary_rows = []
    inner_trials = []

    for row in session_df.itertuples(index=False):
        events = np.load(row.events_path, allow_pickle=True)
        events_df = pd.DataFrame(events, columns=["time_index", "class_id", "condition_id", "session_id"])
        events_df["class_name"] = events_df["class_id"].map(CLASS_MAP)

        inner_df = events_df[events_df["condition_id"] == 1].copy().reset_index(drop=True)
        inner_df["subject"] = row.subject
        inner_df["session"] = row.session
        inner_df["inner_trial_in_session"] = np.arange(1, len(inner_df) + 1)
        inner_trials.append(inner_df)

        class_counts = inner_df["class_name"].value_counts().to_dict()

        epochs = mne.read_epochs(row.eeg_path, preload=False, verbose="ERROR")
        inner_shape = epochs.get_data(copy=False)[events_df["condition_id"].to_numpy() == 1].shape
        summary_rows.append(
            {
                "subject": row.subject,
                "session": row.session,
                "n_inner_trials": len(inner_df),
                "inner_shape": str(inner_shape),
                "class_counts": str(class_counts),
            }
        )

    all_inner_df = pd.concat(inner_trials, ignore_index=True)
    all_inner_df.to_csv(TABLE_DIR / "01_all_inner_trials_labels.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary_rows).to_csv(TABLE_DIR / "02_inner_session_summary.csv", index=False, encoding="utf-8-sig")

    class_summary = all_inner_df.groupby(["subject", "class_name"]).size().unstack(fill_value=0).sort_index()
    class_summary.to_csv(TABLE_DIR / "03_inner_subject_class_counts.csv", encoding="utf-8-sig")

    overall = all_inner_df["class_name"].value_counts().reindex(["Up", "Down", "Right", "Left"])
    pd.DataFrame({"class_name": overall.index, "count": overall.values}).to_csv(
        TABLE_DIR / "04_inner_overall_class_counts.csv", index=False, encoding="utf-8-sig"
    )
    print("已生成 04_inner_condition")


if __name__ == "__main__":
    main()
