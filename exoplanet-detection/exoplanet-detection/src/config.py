"""Central configuration: paths, target definition, and the feature schema.

The single most important design decision in this project is WHICH COLUMNS
ARE FORBIDDEN. The KOI cumulative table mixes (a) physical measurements of
each transit signal with (b) the *outputs* of NASA's human/robotic vetting
process. Training on (b) is target leakage: the model would simply read off
the answer. Many public notebooks make this mistake (and report ~99%
accuracy). We exclude every vetting-derived column below.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "koi_cumulative.csv"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_CV_FOLDS = 5

TARGET_COL = "koi_disposition"          # CONFIRMED / FALSE POSITIVE / CANDIDATE
POSITIVE_CLASS = "CONFIRMED"
NEGATIVE_CLASS = "FALSE POSITIVE"
GROUP_COL = "kepid"                     # host-star id: used for group-aware splits

# ---------------------------------------------------------------------------
# Columns that must NEVER be used as features (target leakage / identifiers)
# ---------------------------------------------------------------------------
LEAKY_OR_ID_COLS = [
    "rowid", "kepid", "kepoi_name",
    "kepler_name",       # assigned ONLY to confirmed planets -> pure leakage
    "koi_disposition",   # the target itself
    "koi_pdisposition",  # pipeline disposition -> near-duplicate of target
    "koi_score",         # vetting disposition score -> direct leakage
    "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec",
    #                  ^ the four false-positive vetting flags = the verdict
    "koi_vet_stat", "koi_vet_date", "koi_disp_prov",
    "koi_comment",       # free text containing vetting flag strings
    "koi_datalink_dvr", "koi_datalink_dvs",
    "koi_tce_delivname", "koi_parm_prov", "koi_sparprov",
    "koi_limbdark_mod", "koi_trans_mod", "koi_fittype",  # provenance strings
    "koi_quarters",      # observing-quarter bitmask string
    "ra", "dec",         # sky position: avoid spatial memorisation
]

# ---------------------------------------------------------------------------
# Physically meaningful features (all measured, none vetting-derived)
# ---------------------------------------------------------------------------
FEATURES = [
    # --- transit geometry & signal ---
    "koi_period",         # orbital period [days]
    "koi_duration",       # transit duration [hrs]
    "koi_depth",          # transit depth [ppm]
    "koi_ror",            # planet-star radius ratio
    "koi_impact",         # impact parameter
    "koi_incl",           # inclination [deg]
    "koi_dor",            # planet-star distance / stellar radius
    "koi_srho",           # fitted stellar density [g/cm^3]
    "koi_num_transits",   # number of observed transits
    "koi_count",          # number of KOIs on this star (multiplicity)
    # --- detection statistics ---
    "koi_model_snr",      # transit signal-to-noise
    "koi_max_sngle_ev",   # max single-event statistic
    "koi_max_mult_ev",    # max multiple-event statistic
    "koi_bin_oedp_sig",   # odd-even depth comparison significance
    # --- derived planetary quantities ---
    "koi_prad",           # planetary radius [Earth radii]
    "koi_sma",            # semi-major axis [AU]
    "koi_teq",            # equilibrium temperature [K]
    "koi_insol",          # insolation flux [Earth flux]
    # --- host-star properties ---
    "koi_steff",          # stellar effective temperature [K]
    "koi_slogg",          # stellar surface gravity log10(cm/s^2)
    "koi_smet",           # stellar metallicity [dex]
    "koi_srad",           # stellar radius [Solar radii]
    "koi_smass",          # stellar mass [Solar masses]
    "koi_kepmag",         # Kepler-band magnitude
    # --- centroid / photometric diagnostics (measurements, not verdicts) ---
    "koi_fwm_stat_sig",   # flux-weighted centroid offset significance
    "koi_dicco_msky",     # PRF centroid offset from out-of-transit centroid
    "koi_dikco_msky",     # PRF centroid offset from KIC position
]
