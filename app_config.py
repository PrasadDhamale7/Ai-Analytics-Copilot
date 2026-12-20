
"""
config.py
Central place for all settings. Nothing else in the app should
hardcode an API key, model name, or magic number — import it from here.
"""

import os
from dotenv import load_dotenv

load_dotenv()  # reads variables from a local .env file

# ---- AI settings (Groq, free tier) ----
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = "openai/gpt-oss-120b"
LLM_MAX_TOKENS = 1024

# ---- File upload settings ----
ALLOWED_EXTENSIONS = [".csv", ".xlsx", ".xls"]
MAX_FILE_SIZE_MB = 50

# ---- Data cleaning defaults ----
NULL_THRESHOLD_DROP_COL = 0.5   # drop a column if more than 50% is missing
OUTLIER_STD_THRESHOLD = 3        # flag values more than 3 std devs from mean

# Text values that mean "missing" even though they're not truly blank.
# Comparison is done after trimming spaces and lowercasing, so "N/A",
# " n/a ", and "n/a" are all treated the same way.
MISSING_VALUE_PLACEHOLDERS = [
    "-", "--", "n/a", "na", "null", "unknown",
    "?", "not available", "not specified", "nil", "",
]

# Column NAMES (lowercase, partial match) that hold personal/identity
# facts about a specific person or thing — gender, ID numbers, etc.
# For these, guessing a value with mode() risks fabricating a specific
# wrong fact about a real person, so they get labeled "Unknown" instead
# of being filled with the most common value.
DO_NOT_GUESS_COLUMNS = [
    "gender", "sex",
    "ssn", "passport", "aadhar", "marital_status",
    "mobile", "phone", "contact_number",
    "pincode", "pin_code", "zip", "zipcode", "postal_code",
]

# Column NAMES (lowercase, partial match) that should ALWAYS be treated
# as numeric, even if some values contain stray text that would otherwise
# make pandas read the whole column as text. Any value that can't convert
# becomes a real missing value (NaN) instead of blocking the whole column.
FORCE_NUMERIC_COLUMNS = [
    "age",
]

# Column NAMES (lowercase, partial match) that should ALWAYS be treated
# as TEXT (varchar), even if every value happens to look like a number.
# These are all identifiers/codes, not quantities — you'd never average
# or add them, and treating them as text preserves things a true numeric
# type would strip or reject:
#   - mobile/phone: leading zeros ("07123456789"), symbols ("+91-98765-43210")
#   - aadhar: sometimes formatted with spaces ("1234 5678 9012"); it's a
#     government ID, not a quantity, same reasoning as phone numbers
#   - pincode/zip: leading zeros (e.g. US zip "02139", or Indian PIN "070001")
#   - country_code/city_code: often alphanumeric ("IN", "US-CA"), and even
#     when numeric, they're categories/labels, not amounts
FORCE_TEXT_COLUMNS = [
    "mobile", "phone", "contact_number",
    "aadhar", "aadhaar",
    "pincode", "pin_code", "zip", "zipcode", "postal_code",
    "country_code", "city_code",
]

# ---- ML settings ----
MAX_ML_ROWS = 100_000
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ---- App settings ----
APP_TITLE = "AI Analytics Copilot"