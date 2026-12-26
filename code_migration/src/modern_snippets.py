"""Code Migration workspace module: modern_snippets.

Modern pandas equivalents (the 'after' side) - the reference migrations.

In the full LLM flow these are produced by the model; here they are the
hand-written gold versions the equivalence harness runs against the legacy
code. The LLM variant (migrate.py) asks the model to produce them and then
runs the SAME equivalence tests - a model translation is accepted only if it
behaves identically on random inputs.

Uses only generated TelcoNova sample data."""
# Portfolio code: code_migration/src/modern_snippets.py

MODERN = {
    "M1_chained_assign": """
def add_flag(df):
    df2 = df.copy()
    df2['expensive'] = (df2['charge'] > 50).astype(int)
    return df2
""",
    "M2_append_loop": """
def concat_frames(frames):
    return pd.concat(frames, ignore_index=True)
""",
    "M3_apply_side_effect": """
def running_total(df):
    df = df.copy()
    df['run'] = df['amount'].cumsum()
    return df
""",
    "M4_deprecated_agg": """
def charge_by_region(df):
    return df.groupby('region')['charge'].mean()
""",
}
