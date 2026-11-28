"""WGO-Bench evaluation: data preparation, model and baseline runners, scoring and reports.

    wgo prepare                       download the 100 episodes (videos + human segments)
    wgo run configs/wgo/<row>.yaml    produce predictions for one benchmark row
    wgo score runs/wgo/<row>/run1     segment F1 + label judge -> scores.jsonl
    wgo report                        results table over every row
"""
