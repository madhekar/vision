import pandas as pd

df = pd.DataFrame({
    "status": ["active", "pending", "invalid_status"],
    "age": [25, -5, 40],
    "email": ["a@test.com", None, "b@test.com"]
})

# 1. Check allowed set of values
valid_status = df["status"].isin(["active", "pending", "closed"])

# 2. Check numeric range
valid_age = df["age"].between(0, 120)

# 3. Check non-null & pattern match
valid_email = df["email"].notna() & df["email"].str.contains(r"@", na=False)

# Verify if entire DataFrame passes
is_valid = (valid_status & valid_age & valid_email).all()

# Extract only the rows that failed validation
invalid_rows = df[~(valid_status & valid_age & valid_email)]


print(invalid_rows)