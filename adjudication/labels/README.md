# Reviewer Label Files

Store each reviewer's completed labels as `adjudication/labels/<reviewer_id>.csv`
using the columns from `adjudication/templates/pilot_review_template.csv`.
Do not pre-fill labels or share another reviewer's labels before independent
review is complete. No label files exist in the baseline repository; the
agreement report correctly shows `BLOCKED` until real reviewers contribute.

Run `python scripts/adjudication_agreement.py` after adding label files.
