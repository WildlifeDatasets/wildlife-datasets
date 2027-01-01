import pandas as pd


def display_statistics(
    df: pd.DataFrame,
    unknown_name: str = "unknown",
    col_label: str = "identity",
) -> None:
    """Prints statistics about the dataframe.

    Args:
        df (pd.DataFrame): A full dataframe of the data.
        unknown_name (str, optional): Name of the unknown class.
        col_label (str, optional): Column name containing individual animal names (labels).
    """

    # Remove the unknown identities
    df_red = df.loc[df[col_label] != unknown_name, col_label]
    df_red.value_counts().reset_index(drop=True).plot(xlabel="identities", ylabel="counts")

    # Compute the total number of identities
    if unknown_name in list(df[col_label].unique()):
        n_identity = len(df[col_label].unique()) - 1
    else:
        n_identity = len(df[col_label].unique())
    n_one = len(df.groupby(col_label).filter(lambda x: len(x) == 1))
    n_unidentified = sum(df[col_label] == unknown_name)

    # Print general statistics
    print(f"Number of identitites            {n_identity}")
    print(f"Number of all animals            {len(df)}")
    print(f"Number of animals with one image {n_one}")
    print(f"Number of unidentified animals   {n_unidentified}")

    # Print statistics about video if present
    if "video" in df.columns:
        print(f"Number of videos                 {len(df[[col_label, 'video']].drop_duplicates())}")

    # Print statistics about time span if present
    if "date" in df.columns:
        span_years = compute_span(df) / (60 * 60 * 24 * 365.25)
        if span_years > 1:
            print(f"Images span                      {span_years:1.1f} years")
        elif span_years * 12 > 1:
            print(f"Images span                      {(span_years * 12):1.1f} months")
        else:
            print(f"Images span                      {(span_years * 365.25):1.0f} days")


def compute_span(df: pd.DataFrame) -> float:
    """Compute the time span of the dataset.

    The span is defined as the time between the first and the last image in the dataset.
    Images without a date are ignored.

    Args:
        df (pd.DataFrame): A full dataframe of the data.

    Returns:
        The span of the dataset in seconds.
    """

    dates = pd.to_datetime(df["date"])
    span = dates.max() - dates.min()
    return span.total_seconds()
