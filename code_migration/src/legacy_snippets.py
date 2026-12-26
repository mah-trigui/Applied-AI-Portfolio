"""Part of the Applied AI Portfolio (code migration / legacy_snippets).

Pre-migration pandas snippets to migrate (the 'before' side of code migration).

Deliberately old-style: chained assignment (SettingWithCopy), .ix-style
positioning, deprecated append loops, apply-with-side-effects. The migration
assistant translates these and the equivalence tests prove behaviour is kept.

All data in this workspace is fictitious TelcoNova data."""
# --- code_migration / legacy_snippets ---------------------------

LEGACY = {
    "M1_chained_assign": """
def add_flag(df):
    sub = df[df['charge'] > 50]
    sub['expensive'] = 1          # SettingWithCopy: silent no-op in new pandas
    df2 = df.copy()
    df2['expensive'] = 0
    df2.loc[df2.index.isin(sub.index), 'expensive'] = 1
    return df2
""",
    "M2_append_loop": """
def concat_frames(frames):
    out = pd.DataFrame()
    for f in frames:
        out = out.append(f)       # removed in pandas 2.0
    return out
""",
    "M3_apply_side_effect": """
total = 0

def running_total(df):
    def f(x):
        global total
        total += x
        return total
    df['run'] = df['amount'].apply(f)
    return df
""",
    "M4_deprecated_agg": """
def charge_by_region(df):
    return df.groupby('region')['charge'].agg(lambda s: s.mean())
""",
}
