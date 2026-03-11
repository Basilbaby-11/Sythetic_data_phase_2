def generate_xag_report(importance_df, top_k=5):
    """
    Rank-based, non-repetitive XAG explanations.
    """

    report = []
    top = importance_df.head(top_k).reset_index(drop=True)

    for rank, row in top.iterrows():
        feature = row["feature"]
        imp = row["importance"]

        if rank == 0:
            explanation = (
                f"'{feature}' is the primary driver of the model "
                f"(importance={imp:.4f}), playing a dominant role in predicting heart disease."
            )
        elif rank in (1, 2):
            explanation = (
                f"'{feature}' acts as a key supporting factor "
                f"(importance={imp:.4f}), reinforcing the model’s prediction alongside other clinical indicators."
            )
        else:
            explanation = (
                f"'{feature}' has a secondary influence "
                f"(importance={imp:.4f}), helping refine predictions in specific cases."
            )

        report.append(explanation)

    return report
