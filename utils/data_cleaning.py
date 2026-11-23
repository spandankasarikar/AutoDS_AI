import pandas as pd
from pandas.api.types import is_numeric_dtype


def clean_dataset(df):
    #create a copy to protect the original dataset
    cleaned_df = df.copy()


    #remove duplicate rows
    cleaned_df = cleaned_df.drop_duplicates()


    #process every column
    for column in cleaned_df.columns:


        #skip columns without missing values
        if not cleaned_df[column].isnull().any():
            continue

        #numerical columns
        if is_numeric_dtype(cleaned_df[column]):
            median_value = cleaned_df[column].median()
            cleaned_df[column] = (
                cleaned_df[column].fillna(median_value)

            
            )

        #categorical columns
        else:
            mode_value = cleaned_df[column].mode(dropna=True)
            if not mode_value.empty:
                cleaned_df[column] = (
                    cleaned_df[column].fillna(mode_value.iloc[0])

                )

            else:
                cleaned_df[column] = (
                    cleaned_df[column].fillna("Unknown"
                                              )
                )

    return cleaned_df 