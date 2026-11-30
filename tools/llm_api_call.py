import json
import os
import re
import string
import time
import traceback
from io import StringIO
from typing import Any, List, Tuple

import gradio as gr
import markdown
import pandas as pd
import spaces
from gradio import Progress
from tqdm import tqdm

from tools import config as app_config
from tools.aws_functions import connect_to_bedrock_runtime
from tools.bedrock_guardrail_batch_status import (
    GUARDRAIL_INTERVENTIONS_SHEET_NAME,
    append_guardrail_batch_status,
    guardrail_categories_from_responses,
    load_guardrail_batch_status,
)
from tools.config import (
    ALL_IN_ONE_USE_LLM_DEDUP,
    BATCH_DEDUPLICATION_EVERY_N_BATCHES,
    BATCH_SIZE_DEFAULT,
    CHOSEN_LOCAL_MODEL_TYPE,
    DEDUPLICATION_THRESHOLD,
    ENABLE_BATCH_DEDUPLICATION,
    ENABLE_VALIDATION,
    INCLUDE_TOPIC_CONFIDENCE,
    LLM_CONTEXT_HEADROOM_FRACTION,
    LLM_CONTEXT_LENGTH,
    LLM_MAX_NEW_TOKENS,
    LLM_SEED,
    MAX_COMMENT_CHARS,
    MAX_GROUPS,
    MAX_OUTPUT_VALIDATION_ATTEMPTS,
    MAX_ROWS,
    MAX_SPACES_GPU_RUN_TIME,
    MAX_TIME_FOR_LOOP,
    MAXIMUM_ALLOWED_TOPICS,
    NUMBER_OF_RETRY_ATTEMPTS,
    OUTPUT_DEBUG_FILES,
    OUTPUT_FOLDER,
    REASONING_SUFFIX,
    RUN_LOCAL_MODEL,
    SKIP_ALL_SUMMARISATION,
    TIMEOUT_WAIT,
    do_summaries_from_config,
    model_name_map,
)
from tools.dedup_summaries import (
    _pass_through_summarisation_outputs,
    deduplicate_topics,
    deduplicate_topics_llm,
    overall_summary,
    process_debug_output_iteration,
    wrapper_summarise_output_topics_per_group,
)
from tools.helper_functions import (
    apply_forced_unassessed_general_topics,
    blank_summary_columns,
    clean_column_name,
    convert_reference_table_to_pivot_table,
    create_topic_summary_df_from_reference_table,
    effective_force_zero_shot_radio,
    ensure_model_in_map,
    ensure_safe_output_folder,
    generate_zero_shot_topics_df,
    get_basic_response_data,
    get_file_name_no_ext,
    has_submitted_candidate_topics,
    load_in_data_file,
    load_in_previous_data_files,
    load_topic_response_pivot,
    normalize_topic_name_for_llm,
    order_topics_for_batch_prompt,
    parse_topic_confidence_value,
    protect_presidio_placeholders,
    put_columns_in_df,
    read_file,
    resolve_column_name,
    resolve_uploaded_file_path,
    restore_presidio_placeholders,
    safe_output_file_path,
    sample_responses_for_topic,
    subsample_responses_for_topic_discovery,
    wrap_text,
    write_candidate_topics_csv,
    write_improved_topics_csv,
    write_topic_discovery_manifest_csv,
)
from tools.llm_funcs import (
    adjust_retry_temperature,
    calculate_tokens_from_metadata,
    call_llm_with_markdown_table_checks,
    construct_azure_client,
    construct_gemini_generative_model,
    create_missing_references_df,
    get_assistant_model,
    get_model,
    get_tokenizer,
)
from tools.prompts import (
    add_existing_topics_assistant_prefill,
    add_existing_topics_prompt,
    add_existing_topics_system_prompt,
    allow_new_topics_prompt,
    confidence_column_prompt,
    confidence_validation_issue,
    default_response_reference_format,
    default_sentiment_prompt,
    force_existing_topics_prompt,
    force_single_topic_prompt,
    improve_topic_names_assistant_prefill,
    improve_topic_names_prompt,
    improve_topic_names_system_prompt,
    initial_table_assistant_prefill,
    initial_table_prompt,
    initial_table_system_prompt,
    negative_neutral_positive_sentiment_prompt,
    negative_or_positive_sentiment_prompt,
    omit_per_row_summary_instruction,
    previous_table_introduction_default,
    structured_summary_prompt,
    validation_prompt_prefix_default,
    validation_prompt_suffix_default,
    validation_prompt_suffix_no_summary,
    validation_prompt_suffix_struct_summary_default,
    validation_system_prompt,
)

max_tokens = LLM_MAX_NEW_TOKENS


def _use_topic_extraction_prompts(produce_structured_summary_radio: str) -> bool:
    """Topic table prompts (not structured-summary mode), including when summaries are skipped."""
    if SKIP_ALL_SUMMARISATION:
        return True
    return produce_structured_summary_radio != "Yes"


def _extraction_user_prompt(prompt: str) -> str:
    if SKIP_ALL_SUMMARISATION:
        return omit_per_row_summary_instruction(prompt)
    return prompt


def _validation_prompt_suffix_template():
    if SKIP_ALL_SUMMARISATION:
        return validation_prompt_suffix_no_summary
    return validation_prompt_suffix_default


timeout_wait = TIMEOUT_WAIT
number_of_api_retry_attempts = NUMBER_OF_RETRY_ATTEMPTS
max_time_for_loop = MAX_TIME_FOR_LOOP
batch_size_default = BATCH_SIZE_DEFAULT
deduplication_threshold = DEDUPLICATION_THRESHOLD
# Light string merge for forced taxonomies: case, apostrophes, near-identical plurals.
FORCE_ZERO_SHOT_FUZZY_THRESHOLD = 92
max_comment_character_length = MAX_COMMENT_CHARS
random_seed = LLM_SEED
reasoning_suffix = REASONING_SUFFIX
max_rows = MAX_ROWS
maximum_allowed_topics = MAXIMUM_ALLOWED_TOPICS
output_debug_files = OUTPUT_DEBUG_FILES

max_text_length = 500

### HELPER FUNCTIONS


def remove_markdown_emphasis(text: str) -> str:
    """
    Remove markdown emphasis characters from text that are not used in general English.
    Removes: ** (bold), * (italic), __ (bold), _ (italic), ~~ (strikethrough), ` (code), # (headers)
    """
    if not isinstance(text, str):
        return text

    # Remove markdown emphasis patterns in order of specificity

    # Remove strikethrough: ~~text~~
    text = re.sub(r"~~([^~]+)~~", r"\1", text)

    # Remove bold with double asterisks: **text** (handles cases with or without spaces)
    text = re.sub(r"\*\*([^*]+?)\*\*", r"\1", text)
    # Remove any remaining double asterisks
    text = text.replace("**", "")

    # Remove bold with double underscores: __text__
    text = re.sub(r"__([^_]+?)__", r"\1", text)
    # Remove any remaining double underscores
    text = text.replace("__", "")

    # Remove italic with single asterisks: *text* (but preserve asterisks that are part of words)
    # Only match when asterisk is at word boundary or surrounded by non-word characters
    text = re.sub(r"(?<!\w)\*([^*\s]+?)\*(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)\*([^*\s]+?)(?!\w)", r"\1", text)  # Handle unpaired *

    # Remove italic with single underscores: _text_ (but preserve underscores in words)
    # Only match when underscore is at word boundary
    text = re.sub(r"(?<!\w)_([^_\s]+?)_(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_([^_\s]+?)(?!\w)", r"\1", text)  # Handle unpaired _

    # Remove inline code: `text`
    text = re.sub(r"`([^`]+?)`", r"\1", text)

    # Remove header markers at the start: # text or ## text etc.
    text = re.sub(r"^#+\s+", "", text)
    text = re.sub(r"^#+", "", text)  # Remove any remaining # at start

    # Clean up any remaining standalone emphasis characters that might be left
    # Only remove if they're clearly not part of words
    text = re.sub(r"(?<!\w)[*_](?!\w)", "", text)

    return text.strip()


def normalise_string(text: str):
    # Replace two or more dashes with a single dash
    text = re.sub(r"-{2,}", "-", text)

    # Replace two or more spaces with a single space
    text = re.sub(r"\s{2,}", " ", text)

    # Replace multiple newlines with a single newline.
    text = re.sub(r"\n{2,}|\r{2,}", "\n", text)

    return text


def reconstruct_markdown_table_from_reference_df(
    reference_df: pd.DataFrame,
    start_row: int = None,
    end_row: int = None,
    sentiment_checkbox: str = "Negative, Neutral, or Positive",
    include_topic_confidence_radio: str = "No",
) -> tuple[str, pd.DataFrame]:
    """
    Reconstructs a markdown table from reference_df data when all_responses_content is missing.
    Filters to only include rows from the current batch if start_row and end_row are provided.

    Parameters:
    - reference_df (pd.DataFrame): The reference dataframe containing topic analysis data
    - start_row (int, optional): The starting row number for the current batch
    - end_row (int, optional): The ending row number for the current batch
    - sentiment_checkbox (str, optional): Sentiment analysis option. When
      "Do not assess sentiment", the reconstructed table omits the Sentiment column.

    Returns:
    - tuple[str, pd.DataFrame]: A tuple containing:
        - str: A markdown table string in the required format
        - pd.DataFrame: A pandas DataFrame with the same data as the markdown table
    """
    if reference_df.empty:
        return "", pd.DataFrame()

    # Filter reference_df to current batch if start_row and end_row are provided
    filtered_df = reference_df.copy()
    if start_row is not None and end_row is not None:
        # Convert Response ID to numeric for filtering
        filtered_df["Response ID"] = pd.to_numeric(
            filtered_df["Response ID"], errors="coerce"
        )
        # Filter to only include rows where Response ID fall within the current batch range
        filtered_df = filtered_df[
            (filtered_df["Response ID"] >= start_row + 1)
            & (filtered_df["Response ID"] <= end_row + 1)
        ]

        if filtered_df.empty:
            return "", pd.DataFrame()

    if (
        "Revised summary" in filtered_df.columns
        and "Summary" not in filtered_df.columns
    ):
        filtered_df = filtered_df.rename(columns={"Revised summary": "Summary"})

    include_sentiment = _assess_sentiment(sentiment_checkbox)
    include_confidence = _include_topic_confidence(include_topic_confidence_radio)
    if include_sentiment:
        if "Sentiment" not in filtered_df.columns:
            filtered_df["Sentiment"] = "Not assessed"
        group_cols = ["General topic", "Subtopic", "Sentiment"]
    else:
        group_cols = ["General topic", "Subtopic"]
    if include_confidence:
        if "Confidence" not in filtered_df.columns:
            filtered_df["Confidence"] = ""
        else:
            filtered_df["Confidence"] = filtered_df["Confidence"].map(
                lambda value: (
                    ""
                    if parse_topic_confidence_value(value) is None
                    else parse_topic_confidence_value(value)
                )
            )
        group_cols = group_cols + ["Confidence"]

    grouped_df = (
        filtered_df.groupby(group_cols, dropna=False)
        .agg(
            {
                "Response ID": lambda x: ", ".join(map(str, sorted(x.unique()))),
                "Summary": "first",  # Take the first summary for each group
            }
        )
        .reset_index()
    )

    # Adjust response references to be relative to the batch (subtract start_row if provided)
    if start_row is not None:
        # Convert response references to relative numbers by subtracting start_row
        def adjust_references(refs_str):
            if not refs_str or refs_str == "":
                return refs_str
            try:
                # Split by comma, convert to int, subtract start_row, convert back to string
                refs = [
                    str(int(ref.strip()) - start_row)
                    for ref in refs_str.split(",")
                    if ref.strip().isdigit()
                ]
                return ", ".join(refs)
            except (ValueError, TypeError):
                return refs_str

        grouped_df["Response ID"] = grouped_df["Response ID"].apply(adjust_references)

    # Clean up the data to handle any NaN values and remove "Rows x to y: " prefix from summary
    cleaned_df = grouped_df.copy()
    markdown_cols = ["General topic", "Subtopic"]
    if include_sentiment:
        markdown_cols.append("Sentiment")
    markdown_cols.extend(["Response ID"])
    if include_confidence:
        markdown_cols.append("Confidence")
    markdown_cols.append("Summary")
    for col in markdown_cols:
        if col in cleaned_df.columns:
            cleaned_df[col] = cleaned_df[col].fillna("").astype(str)

    if not include_sentiment:
        cleaned_df["Sentiment"] = "Not assessed"

    # Remove "Rows x to y: " prefix from summary if present
    cleaned_df["Summary"] = cleaned_df["Summary"].apply(
        lambda x: (
            re.sub(r"^Rows\s+\d+\s+to\s+\d+:\s*", "", x) if isinstance(x, str) else x
        )
    )

    dedupe_cols = ["General topic", "Subtopic", "Response ID"]
    if include_sentiment:
        dedupe_cols.insert(2, "Sentiment")
    cleaned_df.drop_duplicates(dedupe_cols, inplace=True)

    if include_sentiment:
        header_parts = ["General topic", "Subtopic", "Sentiment", "Response ID"]
    else:
        header_parts = ["General topic", "Subtopic", "Response ID"]
    if include_confidence:
        header_parts.append("Confidence")
    header_parts.append("Summary")
    markdown_table = "| " + " | ".join(header_parts) + " |\n"
    markdown_table += "|" + "|".join(["---"] * len(header_parts)) + "|\n"

    for _, row in cleaned_df.iterrows():
        general_topic = row["General topic"]
        subtopic = row["Subtopic"]
        response_refs = row["Response ID"]
        summary = row["Summary"]
        row_parts = [general_topic, subtopic]
        if include_sentiment:
            row_parts.append(row["Sentiment"])
        row_parts.append(response_refs)
        if include_confidence:
            confidence_value = row["Confidence"]
            if confidence_value == "" or pd.isna(confidence_value):
                row_parts.append("")
            else:
                try:
                    row_parts.append(f"{float(confidence_value):.2f}")
                except (TypeError, ValueError):
                    row_parts.append(str(confidence_value))
        row_parts.append(summary)
        markdown_table += "| " + " | ".join(str(part) for part in row_parts) + " |\n"

    return markdown_table, cleaned_df


def _assess_sentiment(sentiment_checkbox: str) -> bool:
    return sentiment_checkbox != "Do not assess sentiment"


def _include_topic_confidence(include_topic_confidence_radio: str) -> bool:
    if isinstance(include_topic_confidence_radio, bool):
        return include_topic_confidence_radio
    if include_topic_confidence_radio is None:
        return INCLUDE_TOPIC_CONFIDENCE
    return str(include_topic_confidence_radio).strip().lower() in {
        "yes",
        "true",
        "1",
    }


def _confidence_choices_prompt(include_topic_confidence_radio: str) -> str:
    if _include_topic_confidence(include_topic_confidence_radio):
        return confidence_column_prompt
    return ""


def _confidence_validation_text(include_topic_confidence_radio: str) -> str:
    if _include_topic_confidence(include_topic_confidence_radio):
        return confidence_validation_issue
    return ""


def _topic_summary_dedup_columns(
    sentiment_checkbox: str, topic_summary_df: pd.DataFrame
) -> List[str]:
    cols = ["General topic", "Subtopic"]
    if (
        _assess_sentiment(sentiment_checkbox)
        and "Sentiment" in topic_summary_df.columns
    ):
        cols.append("Sentiment")
    if "Group" in topic_summary_df.columns:
        cols.append("Group")
    return cols


def _merge_topic_number_keys(
    sentiment_checkbox: str,
    reference_df: pd.DataFrame,
    topic_summary_df: pd.DataFrame,
) -> Tuple[List[str], List[str]]:
    """Return (on_cols, right_table_cols) to join Topic number onto reference_df."""
    on_cols = ["General topic", "Subtopic"]
    if (
        _assess_sentiment(sentiment_checkbox)
        and "Sentiment" in reference_df.columns
        and "Sentiment" in topic_summary_df.columns
    ):
        on_cols.append("Sentiment")
    if "Group" in reference_df.columns and "Group" in topic_summary_df.columns:
        on_cols.append("Group")
    on_cols = [
        c
        for c in on_cols
        if c in reference_df.columns and c in topic_summary_df.columns
    ]
    summary_cols = list(on_cols)
    if "Topic number" in topic_summary_df.columns:
        summary_cols.append("Topic number")
    summary_cols = [c for c in summary_cols if c in topic_summary_df.columns]
    return on_cols, summary_cols


def validate_topics(
    file_data: pd.DataFrame,
    reference_df: pd.DataFrame,
    topic_summary_df: pd.DataFrame,
    file_name: str,
    chosen_cols: List[str],
    batch_size: int,
    model_choice: str,
    in_api_key: str,
    temperature: float,
    max_tokens: int,
    azure_api_key_textbox: str = "",
    azure_endpoint_textbox: str = "",
    reasoning_suffix: str = "",
    group_name: str = "All",
    produce_structured_summary_radio: str = "No",
    force_zero_shot_radio: str = "No",
    force_single_topic_radio: str = "No",
    include_topic_confidence_radio: str = "Yes" if INCLUDE_TOPIC_CONFIDENCE else "No",
    context_textbox: str = "",
    additional_instructions_summary_format: str = "",
    output_folder: str = OUTPUT_FOLDER,
    output_debug_files: str = "False",
    original_full_file_name: str = "",
    additional_validation_issues_provided: str = "",
    max_time_for_loop: int = MAX_TIME_FOR_LOOP,
    sentiment_checkbox: str = "Negative or Positive",
    logged_content: list = None,
    show_previous_table: str = "Yes",
    aws_access_key_textbox: str = "",
    aws_secret_key_textbox: str = "",
    aws_region_textbox: str = "",
    api_url: str = None,
    max_topics_number: int = MAXIMUM_ALLOWED_TOPICS,
    candidate_topics: gr.FileData = None,
    progress=gr.Progress(track_tqdm=True),
) -> Tuple[pd.DataFrame, pd.DataFrame, list, str, int, int, int]:
    """
    Validates topics by re-running the topic extraction process on all batches
    using the consolidated topics from the original run.

    Parameters:
    - file_data (pd.DataFrame): The input data to validate
    - reference_df (pd.DataFrame): The reference dataframe from the original run
    - topic_summary_df (pd.DataFrame): The topic summary dataframe from the original run
    - file_name (str): Name of the file being processed
    - chosen_cols (List[str]): Columns to process
    - batch_size (int): Size of each batch
    - model_choice (str): The model to use for validation
    - in_api_key (str): API key for the model
    - temperature (float): Temperature for the model
    - max_tokens (int): Maximum tokens for the model
    - azure_api_key_textbox (str): Azure API key if using Azure
    - azure_endpoint_textbox (str): Azure endpoint if using Azure
    - reasoning_suffix (str): Suffix for reasoning
    - group_name (str): Name of the group
    - produce_structured_summary_radio (str): Whether to produce structured summaries
    - force_zero_shot_radio (str): Whether to force assignment into submitted candidate topics. Only has an effect when an initial candidate topics file/list is provided.
    - force_single_topic_radio (str): Whether to force single topic
    - context_textbox (str): Context for the validation
    - additional_instructions_summary_format (str): Additional instructions
    - output_folder (str): Output folder for files
    - output_debug_files (str): Whether to output debug files
    - original_full_file_name (str): Original file name
    - additional_validation_issues_provided (str): Additional validation issues provided
    - max_time_for_loop (int): Maximum time for the loop
    - logged_content (list, optional): The logged content from the original run. If None, tables will be reconstructed from reference_df
    - show_previous_table (str): Whether to show the previous table ("Yes" or "No").
    - aws_access_key_textbox (str): AWS access key.
    - aws_secret_key_textbox (str): AWS secret key.
    - progress: Progress bar object

    Returns:
    - Tuple[pd.DataFrame, pd.DataFrame, list, str, int, int, int]: Updated reference_df, topic_summary_df, logged_content, conversation_metadata_str, total_input_tokens, total_output_tokens, total_llm_calls
    """
    print("Starting validation process...")

    force_zero_shot_radio = effective_force_zero_shot_radio(
        force_zero_shot_radio, candidate_topics
    )

    # Ensure custom model_choice is registered in model_name_map
    ensure_model_in_map(model_choice)

    # Calculate number of batches
    num_batches = (len(file_data) + batch_size - 1) // batch_size

    # Initialize model components
    model_choice_clean = model_name_map[model_choice]["short_name"]
    model_source = model_name_map[model_choice]["source"]

    if context_textbox and "The context of this analysis is" not in context_textbox:
        context_textbox = "The context of this analysis is '" + context_textbox + "'."

    # Initialize model objects
    local_model = None
    tokenizer = None
    bedrock_runtime = None

    # Load local model if needed
    if (model_name_map[model_choice]["source"] == "Local") & (RUN_LOCAL_MODEL == "1"):
        local_model = get_model()
        tokenizer = get_tokenizer()

    # Set up bedrock runtime if needed
    if model_source == "AWS":
        bedrock_runtime = connect_to_bedrock_runtime(
            model_name_map,
            model_choice,
            aws_access_key_textbox,
            aws_secret_key_textbox,
            aws_region_textbox,
        )

    # Clean file name for output
    file_name_clean = clean_column_name(
        file_name, max_length=20, front_characters=False
    )
    in_column_cleaned = clean_column_name(chosen_cols, max_length=20)
    model_choice_clean_short = clean_column_name(
        model_choice_clean, max_length=20, front_characters=False
    )

    # Create validation-specific logged content lists
    validation_all_prompts_content = list()
    validation_all_summaries_content = list()
    validation_all_conversation_content = list()
    validation_all_metadata_content = list()
    validation_all_groups_content = list()
    validation_all_batches_content = list()
    validation_all_model_choice_content = list()
    validation_all_validated_content = list()
    validation_all_task_type_content = list()
    validation_all_file_names_content = list()

    # Extract previous summaries from logged content for validation
    if logged_content is None:
        logged_content = list()
    all_responses_content = [
        item.get("response", "") for item in logged_content if "response" in item
    ]

    # Initialize validation dataframes
    validation_reference_df = reference_df.copy()
    validation_topic_summary_df = topic_summary_df.copy()

    # Clean topic names in initial dataframes to ensure consistent formatting throughout processing
    for col_name in ["General topic", "Subtopic"]:
        if (
            col_name in validation_reference_df.columns
            and not validation_reference_df[col_name].isnull().all()
        ):
            validation_reference_df[col_name] = validation_reference_df[col_name].apply(
                normalize_topic_name_for_llm
            )
        if (
            col_name in validation_topic_summary_df.columns
            and not validation_topic_summary_df[col_name].isnull().all()
        ):
            validation_topic_summary_df[col_name] = validation_topic_summary_df[
                col_name
            ].apply(normalize_topic_name_for_llm)

    sentiment_prefix = "In the next column named 'Sentiment', "
    sentiment_suffix = "."
    if sentiment_checkbox == "Negative, Neutral, or Positive":
        sentiment_prompt = (
            sentiment_prefix
            + negative_neutral_positive_sentiment_prompt
            + sentiment_suffix
        )
    elif sentiment_checkbox == "Negative or Positive":
        sentiment_prompt = (
            sentiment_prefix + negative_or_positive_sentiment_prompt + sentiment_suffix
        )
    elif sentiment_checkbox == "Do not assess sentiment":
        sentiment_prompt = ""  # Just remove line completely. Previous: sentiment_prefix + do_not_assess_sentiment_prompt + sentiment_suffix
    else:
        sentiment_prompt = (
            sentiment_prefix + default_sentiment_prompt + sentiment_suffix
        )

    # Validation loop through all batches
    validation_latest_batch_completed = 0
    validation_loop = progress.tqdm(
        range(num_batches),
        total=num_batches,
        desc="Validating topic extraction batches",
        unit="validation batches",
    )

    tic = time.perf_counter()

    for validation_i in validation_loop:
        validation_reported_batch_no = validation_latest_batch_completed + 1
        print("Running validation batch:", validation_reported_batch_no)

        # Call the function to prepare the input table for validation
        (
            validation_simplified_csv_table_path,
            validation_normalised_simple_markdown_table,
            validation_start_row,
            validation_end_row,
            validation_batch_basic_response_df,
        ) = data_file_to_markdown_table(
            file_data,
            file_name,
            chosen_cols,
            validation_latest_batch_completed,
            batch_size,
        )

        if validation_batch_basic_response_df.shape[0] == 1:
            validation_response_reference_format = ""
        else:
            validation_response_reference_format = (
                "\n" + default_response_reference_format
            )

        if validation_normalised_simple_markdown_table:
            validation_response_table_prompt = (
                "Response table:\n" + validation_normalised_simple_markdown_table
            )
        else:
            validation_response_table_prompt = ""

        # If the validation batch of responses contains at least one instance of text. The function will first try to get the previous table from logged outputs, and will reconstruct the table from reference_df data if not available.
        if not reference_df.empty:
            validation_latest_batch_completed = int(validation_latest_batch_completed)
            validation_start_row = int(validation_start_row)
            validation_end_row = int(validation_end_row)

            # Get the previous table from all_responses_content for this batch
            if validation_latest_batch_completed < len(all_responses_content):
                previous_table_content = all_responses_content[
                    validation_latest_batch_completed
                ]
                _, previous_topic_df = reconstruct_markdown_table_from_reference_df(
                    reference_df,
                    validation_start_row,
                    validation_end_row,
                    sentiment_checkbox=sentiment_checkbox,
                    include_topic_confidence_radio=include_topic_confidence_radio,
                )
            else:
                # Try to reconstruct markdown table from reference_df data
                previous_table_content, previous_topic_df = (
                    reconstruct_markdown_table_from_reference_df(
                        reference_df,
                        validation_start_row,
                        validation_end_row,
                        sentiment_checkbox=sentiment_checkbox,
                        include_topic_confidence_radio=include_topic_confidence_radio,
                    )
                )

            # Always use the consolidated topics from the first run for validation
            validation_formatted_system_prompt = validation_system_prompt.format(
                consultation_context=context_textbox,
                column_name=resolve_column_name(chosen_cols),
            )

            # Use the accumulated topic summary from previous validation batches (or initial if first batch)
            validation_existing_topic_summary_df = validation_topic_summary_df.copy()
            validation_existing_topic_summary_df["Number of responses"] = ""
            # validation_existing_topic_summary_df.fillna("", inplace=True)
            validation_existing_topic_summary_df["General topic"] = (
                validation_existing_topic_summary_df["General topic"].str.replace(
                    "(?i)^Nan$", "", regex=True
                )
            )
            validation_existing_topic_summary_df["Subtopic"] = (
                validation_existing_topic_summary_df["Subtopic"].str.replace(
                    "(?i)^Nan$", "", regex=True
                )
            )
            validation_existing_topic_summary_df = (
                validation_existing_topic_summary_df.drop_duplicates()
            )

            # Create topics table to be presented to LLM for validation
            validation_keep_cols = [
                col
                for col in ["General topic", "Subtopic", "Description"]
                if col in validation_existing_topic_summary_df.columns
                and not validation_existing_topic_summary_df[col]
                .replace(r"^\s*$", pd.NA, regex=True)
                .isna()
                .all()
            ]

            validation_topics_df_for_markdown = validation_existing_topic_summary_df[
                validation_keep_cols
            ].drop_duplicates(validation_keep_cols)
            if (
                "General topic" in validation_topics_df_for_markdown.columns
                and "Subtopic" in validation_topics_df_for_markdown.columns
            ):
                validation_topics_df_for_markdown = (
                    validation_topics_df_for_markdown.sort_values(
                        ["General topic", "Subtopic"]
                    )
                )

            if app_config.SHUFFLE_CANDIDATE_TOPICS_IN_BATCH_PROMPTS:
                validation_topics_df_for_markdown = order_topics_for_batch_prompt(
                    validation_topics_df_for_markdown,
                    shuffle=True,
                    random_seed=random_seed + validation_reported_batch_no,
                )
                if not validation_topics_df_for_markdown.empty:
                    print(
                        f"Shuffling {len(validation_topics_df_for_markdown)} suggested topics "
                        f"for validation batch {validation_reported_batch_no} prompt"
                    )

            if "Description" in validation_existing_topic_summary_df:
                if validation_existing_topic_summary_df["Description"].isnull().all():
                    validation_existing_topic_summary_df.drop(
                        "Description", axis=1, inplace=True
                    )

            if not _use_topic_extraction_prompts(produce_structured_summary_radio):
                if "General topic" in validation_topics_df_for_markdown.columns:
                    validation_topics_df_for_markdown = (
                        validation_topics_df_for_markdown.rename(
                            columns={"General topic": "Main heading"}
                        )
                    )
                if "Subtopic" in validation_topics_df_for_markdown.columns:
                    validation_topics_df_for_markdown = (
                        validation_topics_df_for_markdown.rename(
                            columns={"Subtopic": "Subheading"}
                        )
                    )

            # Clean topic names before converting to markdown to ensure consistent formatting
            if "General topic" in validation_topics_df_for_markdown.columns:
                validation_topics_df_for_markdown["General topic"] = (
                    validation_topics_df_for_markdown["General topic"].apply(
                        normalize_topic_name_for_llm
                    )
                )
            if "Subtopic" in validation_topics_df_for_markdown.columns:
                validation_topics_df_for_markdown["Subtopic"] = (
                    validation_topics_df_for_markdown["Subtopic"].apply(
                        normalize_topic_name_for_llm
                    )
                )
            if "Main heading" in validation_topics_df_for_markdown.columns:
                validation_topics_df_for_markdown["Main heading"] = (
                    validation_topics_df_for_markdown["Main heading"].apply(
                        normalize_topic_name_for_llm
                    )
                )
            if "Subheading" in validation_topics_df_for_markdown.columns:
                validation_topics_df_for_markdown["Subheading"] = (
                    validation_topics_df_for_markdown["Subheading"].apply(
                        normalize_topic_name_for_llm
                    )
                )

            validation_unique_topics_markdown = (
                validation_topics_df_for_markdown.to_markdown(index=False)
            )
            validation_unique_topics_markdown = normalise_string(
                validation_unique_topics_markdown
            )

            if force_zero_shot_radio == "Yes":
                validation_topic_assignment_prompt = force_existing_topics_prompt
            else:
                validation_topic_assignment_prompt = allow_new_topics_prompt

            # Should the outputs force only one single topic assignment per response?
            if force_single_topic_radio != "Yes":
                validation_force_single_topic_prompt = ""
            else:
                validation_topic_assignment_prompt = (
                    validation_topic_assignment_prompt.replace(
                        "Assign topics", "Assign a topic"
                    )
                    .replace("assign Subtopics", "assign a Subtopic")
                    .replace("Subtopics", "Subtopic")
                    .replace("Topics", "Topic")
                    .replace("topics", "a topic")
                )

            # Provide new validation issues on a new line if provided
            # if additional_validation_issues_provided:
            #    additional_validation_issues_provided = "\n" + additional_validation_issues_provided

            # Format the validation prompt with the response table and topics
            if _use_topic_extraction_prompts(produce_structured_summary_radio):
                validation_formatted_summary_prompt = add_existing_topics_prompt.format(
                    validate_prompt_prefix=validation_prompt_prefix_default,
                    response_table=validation_response_table_prompt,
                    topics=validation_unique_topics_markdown,
                    topic_assignment=validation_topic_assignment_prompt,
                    force_single_topic=validation_force_single_topic_prompt,
                    sentiment_choices=sentiment_prompt,
                    confidence_choices=_confidence_choices_prompt(
                        include_topic_confidence_radio
                    ),
                    response_reference_format=validation_response_reference_format,
                    add_existing_topics_summary_format=additional_instructions_summary_format,
                    previous_table_introduction=previous_table_introduction_default,
                    previous_table=(
                        previous_table_content if show_previous_table == "Yes" else ""
                    ),
                    validate_prompt_suffix=_validation_prompt_suffix_template().format(
                        additional_validation_issues=(
                            _confidence_validation_text(include_topic_confidence_radio)
                            + additional_validation_issues_provided
                        )
                    ),
                )
            else:
                # Ensure the validation wrapper is applied even for structured summaries
                structured_summary_instructions = structured_summary_prompt.format(
                    response_table=validation_response_table_prompt,
                    topics=validation_unique_topics_markdown,
                    summary_format=additional_instructions_summary_format,
                )

                validation_formatted_summary_prompt = (
                    f"{validation_prompt_prefix_default}"
                    f"{structured_summary_instructions}"
                    f"{previous_table_introduction_default}"
                    f"{previous_table_content if show_previous_table == 'Yes' else ''}"
                    f"{validation_prompt_suffix_struct_summary_default.format(additional_validation_issues=additional_validation_issues_provided)}"
                )

            validation_batch_file_path_details = f"{file_name_clean}_val_batch_{validation_latest_batch_completed + 1}_size_{batch_size}_col_{in_column_cleaned}"

            # Use the helper function to process the validation batch
            (
                validation_new_topic_df,
                validation_new_reference_df,
                validation_new_topic_summary_df,
                validation_is_error,
                validation_current_prompt_content_logged,
                validation_current_summary_content_logged,
                validation_current_conversation_content_logged,
                validation_current_metadata_content_logged,
                validation_topic_table_out_path,
                validation_reference_table_out_path,
                validation_topic_summary_df_out_path,
            ) = process_batch_with_llm(
                is_first_batch=False,
                formatted_system_prompt=validation_formatted_system_prompt,
                formatted_prompt=_extraction_user_prompt(
                    validation_formatted_summary_prompt
                ),
                batch_file_path_details=validation_batch_file_path_details,
                model_source=model_source,
                model_choice=model_choice,
                in_api_key=in_api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                azure_api_key_textbox=azure_api_key_textbox,
                azure_endpoint_textbox=azure_endpoint_textbox,
                reasoning_suffix=reasoning_suffix,
                local_model=local_model,
                tokenizer=tokenizer,
                bedrock_runtime=bedrock_runtime,
                reported_batch_no=validation_reported_batch_no,
                response_text="",
                whole_conversation=list(),
                all_metadata_content=list(),
                start_row=validation_start_row,
                end_row=validation_end_row,
                model_choice_clean=model_choice_clean,
                log_files_output_paths=list(),
                existing_reference_df=validation_reference_df,
                existing_topic_summary_df=validation_existing_topic_summary_df,
                batch_size=batch_size,
                batch_basic_response_df=validation_batch_basic_response_df,
                group_name=group_name,
                produce_structured_summary_radio=produce_structured_summary_radio,
                output_folder=output_folder,
                output_debug_files=output_debug_files,
                task_type="Validation",
                assistant_prefill=add_existing_topics_assistant_prefill,
                api_url=api_url,
                sentiment_checkbox=sentiment_checkbox,
                force_zero_shot_radio=force_zero_shot_radio,
                include_topic_confidence_radio=include_topic_confidence_radio,
            )

            if validation_new_topic_df.empty:
                validation_new_topic_df = previous_topic_df
                # print("Validation new topic df is empty, using previous topic df:", validation_new_topic_df)
                # print("Validation new topic df columns:", validation_new_topic_df.columns)

            # Collect conversation metadata from validation batch
            if validation_current_metadata_content_logged:
                validation_all_metadata_content.append(
                    validation_current_metadata_content_logged
                )

            validation_all_prompts_content.append(
                validation_current_prompt_content_logged
            )
            validation_all_summaries_content.append(
                validation_current_summary_content_logged
            )
            validation_all_conversation_content.append(
                validation_current_conversation_content_logged
            )
            validation_all_groups_content.append(group_name)
            validation_all_batches_content.append(
                f"Validation {validation_reported_batch_no}:"
            )
            validation_all_model_choice_content.append(model_choice_clean_short)
            validation_all_validated_content.append("Yes")
            validation_all_task_type_content.append("Validation")
            validation_all_file_names_content.append(original_full_file_name)

            # print("Appended to logs")

            # Update validation dataframes with validation results
            # For validation, we need to accumulate results from each batch, not overwrite them
            # The validation_new_* dataframes contain the results for the current batch
            # We need to concatenate them with the existing validation dataframes

            # For reference_df, we need to be careful about duplicates
            if not validation_new_reference_df.empty:
                # Check if the new reference_df is the same as the existing one (indicating "no change" response)
                # This happens when the LLM responds with "no change" and returns the existing data
                if validation_new_reference_df.equals(validation_reference_df):
                    print(
                        "Validation new reference df is identical to existing df (no change response), skipping concatenation"
                    )
                else:
                    # print("Validation new reference df is not empty, appending new table to validation reference df")
                    # Remove any existing entries for this batch range to avoid duplicates
                    start_row_reported = int(validation_start_row) + 1
                    end_row_reported = int(validation_end_row) + 1
                    validation_reference_df["Start row of group"] = (
                        validation_reference_df["Start row of group"].astype(int)
                    )

                    # Remove existing entries for this batch range from validation_reference_df
                    if "Start row of group" in validation_reference_df.columns:
                        validation_reference_df = validation_reference_df[
                            ~(
                                (
                                    validation_reference_df["Start row of group"]
                                    >= start_row_reported
                                )
                                & (
                                    validation_reference_df["Start row of group"]
                                    <= end_row_reported
                                )
                            )
                        ]

                    # Concatenate the new results
                    validation_reference_df = pd.concat(
                        [
                            _dedupe_dataframe_column_names(
                                validation_reference_df
                            ).reset_index(drop=True),
                            _dedupe_dataframe_column_names(
                                validation_new_reference_df
                            ).reset_index(drop=True),
                        ],
                        ignore_index=True,
                    ).dropna(how="all")

            # Rebuild topic_summary_df from accumulated reference_df to ensure consistency
            # This properly aggregates response counts and handles all dimensions (General topic, Subtopic, Sentiment, Group)
            if not validation_reference_df.empty:
                validation_topic_summary_df = (
                    create_topic_summary_df_from_reference_table(
                        validation_reference_df, sentiment_checkbox=sentiment_checkbox
                    )
                )

        else:
            print(
                "Current validation batch of responses contains no text, moving onto next. Batch number:",
                str(validation_latest_batch_completed + 1),
                ". Start row:",
                validation_start_row,
                ". End row:",
                validation_end_row,
            )

        # Increase validation batch counter
        validation_latest_batch_completed += 1

        # Check if we've exceeded max time for validation loop
        validation_toc = time.perf_counter()
        validation_final_time = validation_toc - tic

        if validation_final_time > max_time_for_loop:
            print("Max time reached during validation, breaking validation loop.")
            if progress:
                validation_loop.close()
                tqdm._instances.clear()
            break

        # Deduplicate topics after each batch if enabled and conditions are met
        if (
            ENABLE_BATCH_DEDUPLICATION
            and produce_structured_summary_radio == "No"
            and not validation_reference_df.empty
            and not validation_topic_summary_df.empty
            and validation_latest_batch_completed % BATCH_DEDUPLICATION_EVERY_N_BATCHES
            == 0
        ):
            print(
                f"Deduplicating topics after validation batch {validation_latest_batch_completed}..."
            )
            # Create temporary file names for deduplication
            reference_table_file_name = f"{file_name_clean}_val_batch_{validation_latest_batch_completed}_reference"
            unique_topics_table_file_name = f"{file_name_clean}_val_batch_{validation_latest_batch_completed}_unique_topics"

            validation_num_batches = None
            validation_data_file_names_textbox = file_name if file_name else None

            # Clean General topic and Subtopic columns using the same process as zero-shot topics
            for col_name in ["General topic", "Subtopic"]:
                for df in [validation_reference_df, validation_topic_summary_df]:
                    if col_name in df.columns and not df[col_name].isnull().all():
                        df[col_name] = df[col_name].apply(normalize_topic_name_for_llm)
            validation_reference_df = apply_forced_unassessed_general_topics(
                validation_reference_df, force_zero_shot_radio
            )
            validation_topic_summary_df = apply_forced_unassessed_general_topics(
                validation_topic_summary_df, force_zero_shot_radio
            )

            try:
                topics_before = validation_topic_summary_df.drop_duplicates(
                    subset=["General topic", "Subtopic"]
                ).shape[0]
                # Check Group values before deduplication for better diagnostics
                input_groups_before = (
                    validation_topic_summary_df["Group"].nunique()
                    if "Group" in validation_topic_summary_df.columns
                    else 0
                )
                input_ref_groups_before = (
                    validation_reference_df["Group"].nunique()
                    if "Group" in validation_reference_df.columns
                    else 0
                )
                # Call deduplicate_topics function
                (
                    validation_reference_df,
                    validation_topic_summary_df,
                    _,
                    _,
                    _,
                ) = deduplicate_topics(
                    reference_df=validation_reference_df,
                    topic_summary_df=validation_topic_summary_df,
                    reference_table_file_name=reference_table_file_name,
                    unique_topics_table_file_name=unique_topics_table_file_name,
                    in_excel_sheets="",  # in_excel_sheets not available in validate_topics
                    merge_sentiment="No",
                    merge_general_topics="No",
                    score_threshold=(
                        FORCE_ZERO_SHOT_FUZZY_THRESHOLD
                        if force_zero_shot_radio == "Yes"
                        else 95
                    ),
                    in_data_files=None,
                    chosen_cols=(
                        chosen_cols
                        if isinstance(chosen_cols, list)
                        else [chosen_cols] if chosen_cols else []
                    ),
                    output_folder=output_folder,
                    deduplicate_topics="Yes",
                    output_files="False",
                    total_number_of_batches=validation_num_batches,
                    data_file_names_textbox=validation_data_file_names_textbox,
                )
                topics_after = validation_topic_summary_df.drop_duplicates(
                    subset=["General topic", "Subtopic"]
                ).shape[0]
                # Check Group values after deduplication
                output_groups_after = (
                    validation_topic_summary_df["Group"].nunique()
                    if "Group" in validation_topic_summary_df.columns
                    else 0
                )
                output_ref_groups_after = (
                    validation_reference_df["Group"].nunique()
                    if "Group" in validation_reference_df.columns
                    else 0
                )
                print(
                    f"Topics deduplicated successfully after validation batch {validation_latest_batch_completed}. "
                    f"Topics before: {topics_before}, Topics after: {topics_after}"
                )
                if topics_after > topics_before:
                    print(
                        f"WARNING: Number of topics increased from {topics_before} to {topics_after}. "
                        f"This may be due to Group column differences or new topic combinations created during deduplication. "
                        f"Input topic_summary_df had {input_groups_before} unique Group values, "
                        f"Input reference_df had {input_ref_groups_before} unique Group values. "
                        f"Output topic_summary_df has {output_groups_after} unique Group values, "
                        f"Output reference_df has {output_ref_groups_after} unique Group values."
                    )
            except Exception as e:
                print(
                    f"Warning: Deduplication failed after validation batch {validation_latest_batch_completed}: {str(e)}. Continuing with original topics."
                )

            # Check if number of topics exceeds max_topics_number and use LLM deduplication if needed
            topics_after_dedup = validation_topic_summary_df.drop_duplicates(
                subset=["General topic", "Subtopic"]
            ).shape[0]
            if topics_after_dedup > max_topics_number:
                print(
                    f"Number of topics ({topics_after_dedup}) exceeds max_topics_number ({max_topics_number}). "
                    f"Using LLM-based deduplication after validation batch {validation_latest_batch_completed}..."
                )
                try:
                    # Prepare file names for LLM deduplication
                    reference_table_file_name_llm = f"{file_name_clean}_val_batch_{validation_latest_batch_completed}_reference_llm"
                    unique_topics_table_file_name_llm = f"{file_name_clean}_val_batch_{validation_latest_batch_completed}_unique_topics_llm"

                    # Prepare in_data_files - use file_data if available
                    in_data_files_for_llm_dedup = (
                        file_data if not file_data.empty else None
                    )

                    # Store topics count before LLM deduplication
                    topics_before_llm_dedup = (
                        validation_topic_summary_df.drop_duplicates(
                            subset=["General topic", "Subtopic"]
                        ).shape[0]
                    )

                    # Call deduplicate_topics_llm function
                    (
                        validation_reference_df,
                        validation_topic_summary_df,
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                    ) = deduplicate_topics_llm(
                        reference_df=validation_reference_df,
                        topic_summary_df=validation_topic_summary_df,
                        reference_table_file_name=reference_table_file_name_llm,
                        unique_topics_table_file_name=unique_topics_table_file_name_llm,
                        model_choice=model_choice,
                        in_api_key=in_api_key,
                        temperature=temperature,
                        model_source=model_source,
                        local_model=(
                            local_model if "local_model" in locals() else None
                        ),
                        tokenizer=tokenizer if "tokenizer" in locals() else None,
                        assistant_model=None,  # assistant_model not typically available in this scope
                        in_excel_sheets="",  # in_excel_sheets not available in validate_topics
                        merge_sentiment="No",
                        merge_general_topics="Yes",
                        in_data_files=in_data_files_for_llm_dedup,
                        chosen_cols=(
                            chosen_cols
                            if isinstance(chosen_cols, list)
                            else [chosen_cols] if chosen_cols else []
                        ),
                        output_folder=output_folder,
                        candidate_topics=None,
                        azure_endpoint=azure_endpoint_textbox,
                        output_debug_files=output_debug_files,
                        api_url=api_url,
                        aws_access_key_textbox=aws_access_key_textbox,
                        aws_secret_key_textbox=aws_secret_key_textbox,
                        aws_region_textbox=aws_region_textbox,
                        azure_api_key_textbox=azure_api_key_textbox,
                        model_name_map=model_name_map,
                        output_files="False",
                        sentiment_checkbox=sentiment_checkbox,
                    )
                    # Rebuild topic_summary_df from updated reference_df to ensure consistency
                    # This ensures the topic count reflects the actual merged state
                    if not validation_reference_df.empty:
                        validation_topic_summary_df = (
                            create_topic_summary_df_from_reference_table(
                                validation_reference_df,
                                sentiment_checkbox=sentiment_checkbox,
                            )
                        )

                    topics_after_llm_dedup = (
                        validation_topic_summary_df.drop_duplicates(
                            subset=["General topic", "Subtopic"]
                        ).shape[0]
                    )
                    print(
                        f"LLM-based deduplication completed successfully after validation batch {validation_latest_batch_completed}. "
                        f"Number of topics before LLM deduplication: {topics_before_llm_dedup}, Number of topics after LLM deduplication: {topics_after_llm_dedup}"
                    )
                except Exception as e:
                    print(
                        f"Warning: LLM-based deduplication failed after validation batch {validation_latest_batch_completed}: {str(e)}. "
                        f"Continuing with existing topics."
                    )

    # Combine validation logged content
    validation_all_logged_content = [
        {
            "prompt": prompt,
            "response": summary,
            "metadata": metadata,
            "batch": batch,
            "model_choice": model_choice,
            "validated": validated,
            "group": group,
            "task_type": task_type,
            "file_name": file_name,
        }
        for prompt, summary, metadata, batch, model_choice, validated, group, task_type, file_name in zip(
            validation_all_prompts_content,
            validation_all_summaries_content,
            validation_all_metadata_content,
            validation_all_batches_content,
            validation_all_model_choice_content,
            validation_all_validated_content,
            validation_all_groups_content,
            validation_all_task_type_content,
            validation_all_file_names_content,
        )
    ]

    # Append validation content to original logged content
    updated_logged_content = list(logged_content) + list(validation_all_logged_content)

    # Combine validation conversation metadata
    validation_conversation_metadata_str = " ".join(validation_all_metadata_content)

    # Ensure consistent Topic number assignment by recreating topic_summary_df from reference_df
    if not validation_reference_df.empty:
        validation_topic_summary_df = create_topic_summary_df_from_reference_table(
            validation_reference_df, sentiment_checkbox=sentiment_checkbox
        )

    # Sort output dataframes
    validation_reference_df["Response ID"] = (
        validation_reference_df["Response ID"].astype(float).astype(int)
    )
    validation_reference_df["Start row of group"] = validation_reference_df[
        "Start row of group"
    ].astype(int)
    validation_reference_df.drop_duplicates(
        ["Response ID", "General topic", "Subtopic", "Sentiment"], inplace=True
    )
    validation_reference_df.sort_values(
        [
            "Group",
            "Start row of group",
            "Response ID",
            "General topic",
            "Subtopic",
            "Sentiment",
        ],
        inplace=True,
    )

    validation_topic_summary_df["Number of responses"] = validation_topic_summary_df[
        "Number of responses"
    ].astype(int)
    validation_topic_summary_df.drop_duplicates(
        _topic_summary_dedup_columns(sentiment_checkbox, validation_topic_summary_df),
        inplace=True,
    )
    topic_sort_cols = [
        "Group",
        "Number of responses",
        "General topic",
        "Subtopic",
    ]
    topic_sort_asc = [True, False, True, True]
    if (
        _assess_sentiment(sentiment_checkbox)
        and "Sentiment" in validation_topic_summary_df.columns
    ):
        topic_sort_cols.append("Sentiment")
        topic_sort_asc.append(True)
    validation_topic_summary_df.sort_values(
        topic_sort_cols,
        ascending=topic_sort_asc,
        inplace=True,
    )

    print("Validation process completed.")

    return (
        validation_reference_df,
        validation_topic_summary_df,
        updated_logged_content,
        validation_conversation_metadata_str,
    )


# Define validation wrapper function
def validate_topics_wrapper(
    file_data: pd.DataFrame,
    reference_df: pd.DataFrame,
    topic_summary_df: pd.DataFrame,
    file_name: str,
    chosen_cols: List[str],
    batch_size: int,
    model_choice: str,
    in_api_key: str,
    temperature: float,
    max_tokens: int,
    azure_api_key_textbox: str,
    azure_endpoint_textbox: str,
    reasoning_suffix: str,
    group_name: str,
    produce_structured_summary_radio: str,
    force_zero_shot_radio: str,
    force_single_topic_radio: str,
    include_topic_confidence_radio: str,
    context_textbox: str,
    additional_instructions_summary_format: str,
    output_folder: str,
    output_debug_files: str,
    original_full_file_name: str,
    additional_validation_issues_provided: str,
    max_time_for_loop: int,
    in_data_files: Any = None,
    sentiment_checkbox: str = "Negative or Positive",
    logged_content: List[dict] = None,
    show_previous_table: str = "Yes",
    aws_access_key_textbox: str = "",
    aws_secret_key_textbox: str = "",
    aws_region_textbox: str = "",
    api_url: str = None,
    max_topics_number: int = MAXIMUM_ALLOWED_TOPICS,
    candidate_topics: gr.FileData = None,
    progress=gr.Progress(track_tqdm=True),
) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict], str, int, int, int, List[str]]:
    """
    Wrapper function for validate_topics that processes data grouped by Group values and accumulates results,
    similar to wrapper_extract_topics_per_column_value.

    Args:
        file_data (pd.DataFrame): The input data to validate.
        reference_df (pd.DataFrame): The reference dataframe from the original run.
        topic_summary_df (pd.DataFrame): The topic summary dataframe from the original run.
        file_name (str): Name of the file being processed.
        chosen_cols (List[str]): Columns to process.
        batch_size (int): Size of each batch.
        model_choice (str): The model to use for validation.
        in_api_key (str): API key for the model.
        temperature (float): Temperature for the model.
        max_tokens (int): Maximum tokens for the model.
        azure_api_key_textbox (str): Azure API key if using Azure.
        azure_endpoint_textbox (str): Azure endpoint if using Azure.
        reasoning_suffix (str): Suffix for reasoning.
        group_name (str): Name of the group.
        produce_structured_summary_radio (str): Whether to produce structured summaries ("Yes" or "No").
        force_zero_shot_radio (str): Whether to force assignment into submitted candidate topics ("Yes" or "No"). Only has an effect when an initial candidate topics file/list is provided.
        force_single_topic_radio (str): Whether to force single topic ("Yes" or "No").
        context_textbox (str): Context for the validation.
        additional_instructions_summary_format (str): Additional instructions for summary format.
        output_folder (str): Output folder for files.
        output_debug_files (str): Whether to output debug files ("True" or "False").
        original_full_file_name (str): Original file name.
        additional_validation_issues_provided (str): Additional validation issues provided.
        max_time_for_loop (int): Maximum time for the loop.
        in_data_files (Any, optional): The input data files (e.g., Gradio FileData). If None, file_data must be provided.
        sentiment_checkbox (str): Sentiment analysis option.
        logged_content (List[dict], optional): The logged content from the original run. If None, tables will be reconstructed from reference_df.
        show_previous_table (str): Whether to show the previous table ("Yes" or "No").
        aws_access_key_textbox (str): AWS access key.
        aws_secret_key_textbox (str): AWS secret key.
        progress (gr.Progress): Progress bar object.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, List[dict], str, int, int, int, List[str]]:
            Accumulated reference_df, topic_summary_df, logged_content, conversation_metadata_str,
            total_input_tokens, total_output_tokens, total_llm_calls, and a list of output file paths.
    """

    # Ensure custom model_choice is registered in model_name_map
    ensure_model_in_map(model_choice)

    # Handle None logged_content
    if logged_content is None:
        logged_content = list()

    # If you have a file input but no file data it hasn't yet been loaded. Load it here.
    if file_data.empty:
        print("No data table found, loading from file")
        try:
            (
                in_colnames_drop,
                in_excel_sheets,
                file_name,
                join_colnames,
                join_colnames_drop,
            ) = put_columns_in_df(in_data_files)
            file_data, file_name, num_batches = load_in_data_file(
                in_data_files, chosen_cols, batch_size_default, in_excel_sheets
            )
        except Exception as e:
            out_message = "Could not load in data file due to: " + str(e)
            print(out_message)
            raise Exception(out_message)

    if file_data.shape[0] > max_rows:
        out_message = (
            "Your data has more than "
            + str(max_rows)
            + " rows, which has been set as the maximum in the application configuration."
        )
        print(out_message)
        raise Exception(out_message)

    if group_name is None:
        print("No grouping column found")
        file_data["group_col"] = "All"
        group_name = "group_col"

    if group_name not in file_data.columns:
        raise ValueError(f"Selected column '{group_name}' not found in file_data.")

    # Get unique Group values from the input dataframes
    unique_groups = list()
    if "Group" in reference_df.columns and not reference_df["Group"].isnull().all():
        unique_groups = reference_df["Group"].unique()
    elif (
        "Group" in topic_summary_df.columns
        and not topic_summary_df["Group"].isnull().all()
    ):
        unique_groups = topic_summary_df["Group"].unique()
    else:
        # If no Group column exists, use the provided group_name
        unique_groups = [group_name]

    # Limit to MAX_GROUPS if there are too many
    if len(unique_groups) > MAX_GROUPS:
        print(
            f"Warning: More than {MAX_GROUPS} unique groups found. Processing only the first {MAX_GROUPS}."
        )
        unique_groups = unique_groups[:MAX_GROUPS]

    print(f"Processing validation for {len(unique_groups)} groups: {unique_groups}")

    # Initialise accumulators for results across all groups
    acc_reference_df = pd.DataFrame()
    acc_topic_summary_df = pd.DataFrame()
    acc_logged_content = list()
    acc_conversation_metadata = ""
    acc_input_tokens = 0
    acc_output_tokens = 0
    acc_llm_calls = 0
    acc_output_files = list()

    if len(unique_groups) == 1:
        # If only one unique value, no need for progress bar, iterate directly
        loop_object = unique_groups
    else:
        # If multiple unique values, use tqdm progress bar
        loop_object = progress.tqdm(
            unique_groups, desc="Validating groups", unit="groups"
        )

    # Process each group separately
    for i, current_group in enumerate(loop_object):
        print(
            f"\nProcessing validation for group: {current_group} ({i+1}/{len(unique_groups)})"
        )

        # Filter data for current group
        if "Group" in reference_df.columns:
            group_reference_df = reference_df[
                reference_df["Group"] == current_group
            ].copy()
        else:
            group_reference_df = reference_df.copy()

        if "Group" in topic_summary_df.columns:
            group_topic_summary_df = topic_summary_df[
                topic_summary_df["Group"] == current_group
            ].copy()
        else:
            group_topic_summary_df = topic_summary_df.copy()

        # Filter file_data if it has a Group column
        if "Group" in file_data.columns:
            group_file_data = file_data[file_data["Group"] == current_group].copy()
        else:
            group_file_data = file_data.copy()

        # Skip if no data for this group
        if group_reference_df.empty and group_topic_summary_df.empty:
            print(f"No data for group {current_group}. Skipping.")
            continue

        try:
            # Call validate_topics for this group
            (
                validation_reference_df,
                validation_topic_summary_df,
                updated_logged_content,
                validation_conversation_metadata_str,
            ) = validate_topics(
                file_data=group_file_data,
                reference_df=group_reference_df,
                topic_summary_df=group_topic_summary_df,
                file_name=file_name,
                chosen_cols=chosen_cols,
                batch_size=batch_size,
                model_choice=model_choice,
                in_api_key=in_api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                azure_api_key_textbox=azure_api_key_textbox,
                azure_endpoint_textbox=azure_endpoint_textbox,
                reasoning_suffix=reasoning_suffix,
                group_name=current_group,
                produce_structured_summary_radio=produce_structured_summary_radio,
                force_zero_shot_radio=force_zero_shot_radio,
                force_single_topic_radio=force_single_topic_radio,
                include_topic_confidence_radio=include_topic_confidence_radio,
                context_textbox=context_textbox,
                additional_instructions_summary_format=additional_instructions_summary_format,
                output_folder=output_folder,
                output_debug_files=output_debug_files,
                original_full_file_name=original_full_file_name,
                additional_validation_issues_provided=additional_validation_issues_provided,
                max_time_for_loop=max_time_for_loop,
                sentiment_checkbox=sentiment_checkbox,
                logged_content=logged_content,
                show_previous_table=show_previous_table,
                aws_access_key_textbox=aws_access_key_textbox,
                aws_secret_key_textbox=aws_secret_key_textbox,
                aws_region_textbox=aws_region_textbox,
                api_url=api_url,
                max_topics_number=max_topics_number,
                candidate_topics=candidate_topics,
            )

            # Accumulate results
            if not validation_reference_df.empty:
                acc_reference_df = pd.concat(
                    [acc_reference_df, validation_reference_df], ignore_index=True
                )
                acc_reference_df.drop_duplicates(
                    ["Response ID", "General topic", "Subtopic", "Sentiment"],
                    inplace=True,
                )
            if not validation_topic_summary_df.empty:
                acc_topic_summary_df = pd.concat(
                    [acc_topic_summary_df, validation_topic_summary_df],
                    ignore_index=True,
                )
                acc_topic_summary_df.drop_duplicates(
                    _topic_summary_dedup_columns(
                        sentiment_checkbox, acc_topic_summary_df
                    ),
                    inplace=True,
                )

            acc_logged_content.extend(updated_logged_content)
            acc_conversation_metadata += (
                ("\n---\n" if acc_conversation_metadata else "")
                + f"Validation for group {current_group}:\n"
                + validation_conversation_metadata_str
            )

            # Calculate token counts for this group
            group_input_tokens, group_output_tokens, group_llm_calls = (
                calculate_tokens_from_metadata(
                    validation_conversation_metadata_str, model_choice, model_name_map
                )
            )

            acc_input_tokens += int(group_input_tokens)
            acc_output_tokens += int(group_output_tokens)
            acc_llm_calls += int(group_llm_calls)

            print(f"Group {current_group} validation completed.")

        except Exception as e:
            print(f"Error processing validation for group {current_group}: {e}")
            continue

    # Create consolidated output files
    file_name_clean = clean_column_name(file_name, max_length=20)
    clean_column_name(chosen_cols, max_length=20)
    model_choice_clean = model_name_map[model_choice]["short_name"]
    model_choice_clean_short = clean_column_name(
        model_choice_clean, max_length=20, front_characters=False
    )

    # Create consolidated output file paths
    validation_reference_table_path = f"{output_folder}{file_name_clean}_all_final_reference_table_{model_choice_clean_short}_valid.csv"
    validation_unique_topics_path = f"{output_folder}{file_name_clean}_all_final_unique_topics_{model_choice_clean_short}_valid.csv"

    # Need to join "Topic number" onto acc_reference_df
    # If any blanks, there is an issue somewhere, drop and redo
    if "Topic number" in acc_reference_df.columns:
        try:
            # Convert to numeric first to avoid dtype issues with object arrays
            topic_num_series = pd.to_numeric(
                acc_reference_df["Topic number"], errors="coerce"
            )
            if topic_num_series.isnull().any():
                acc_reference_df = acc_reference_df.drop("Topic number", axis=1)
        except (TypeError, ValueError):
            # If conversion fails, drop the column to be safe
            acc_reference_df = acc_reference_df.drop("Topic number", axis=1)

    if "Topic number" not in acc_reference_df.columns:
        if "Topic number" in acc_topic_summary_df.columns:
            if "General topic" in acc_topic_summary_df.columns:
                on_cols, summary_cols = _merge_topic_number_keys(
                    sentiment_checkbox, acc_reference_df, acc_topic_summary_df
                )
                if on_cols and summary_cols:
                    acc_reference_df = acc_reference_df.merge(
                        acc_topic_summary_df[summary_cols],
                        on=on_cols,
                        how="left",
                    )
                # Sort output dataframes
                acc_reference_df["Response ID"] = (
                    acc_reference_df["Response ID"].astype(float).astype(int)
                )
                acc_reference_df["Start row of group"] = acc_reference_df[
                    "Start row of group"
                ].astype(int)
                ref_sort_cols = [
                    "Group",
                    "Start row of group",
                    "Response ID",
                    "General topic",
                    "Subtopic",
                ]
                if (
                    _assess_sentiment(sentiment_checkbox)
                    and "Sentiment" in acc_reference_df.columns
                ):
                    ref_sort_cols.append("Sentiment")
                acc_reference_df.sort_values(ref_sort_cols, inplace=True)
            elif "Main heading" in acc_topic_summary_df.columns:
                acc_reference_df = acc_reference_df.merge(
                    acc_topic_summary_df[
                        ["Main heading", "Subheading", "Topic number"]
                    ],
                    on=["Main heading", "Subheading"],
                    how="left",
                )
                # Sort output dataframes
                acc_reference_df["Response ID"] = (
                    acc_reference_df["Response ID"].astype(float).astype(int)
                )
                acc_reference_df["Start row of group"] = acc_reference_df[
                    "Start row of group"
                ].astype(int)
                acc_reference_df.sort_values(
                    [
                        "Group",
                        "Start row of group",
                        "Response ID",
                        "Main heading",
                        "Subheading",
                        "Topic number",
                    ],
                    inplace=True,
                )

    if "General topic" in acc_topic_summary_df.columns:
        acc_topic_summary_df["Number of responses"] = acc_topic_summary_df[
            "Number of responses"
        ].astype(int)
        v_topic_sort_cols = [
            "Group",
            "Number of responses",
            "General topic",
            "Subtopic",
        ]
        v_topic_sort_asc = [True, False, True, True]
        if (
            _assess_sentiment(sentiment_checkbox)
            and "Sentiment" in acc_topic_summary_df.columns
        ):
            v_topic_sort_cols.append("Sentiment")
            v_topic_sort_asc.append(True)
        acc_topic_summary_df.sort_values(
            v_topic_sort_cols,
            ascending=v_topic_sort_asc,
            inplace=True,
        )
    elif "Main heading" in acc_topic_summary_df.columns:
        acc_topic_summary_df["Number of responses"] = acc_topic_summary_df[
            "Number of responses"
        ].astype(int)
        acc_topic_summary_df.sort_values(
            [
                "Group",
                "Number of responses",
                "Main heading",
                "Subheading",
                "Topic number",
            ],
            ascending=[True, False, True, True, True],
            inplace=True,
        )

    # Save consolidated validation dataframes to CSV
    if not acc_reference_df.empty:
        acc_reference_df.drop(["1", "2", "3"], axis=1, errors="ignore").to_csv(
            validation_reference_table_path, index=None, encoding="utf-8-sig"
        )
        acc_output_files.append(validation_reference_table_path)

    if not acc_topic_summary_df.empty:
        acc_topic_summary_df.drop(["1", "2", "3"], axis=1, errors="ignore").to_csv(
            validation_unique_topics_path, index=None, encoding="utf-8-sig"
        )
        acc_output_files.append(validation_unique_topics_path)

    if "Group" in acc_reference_df.columns:
        # Create missing references dataframe using consolidated data from all groups
        # This ensures we correctly identify missing references across all groups
        # Get all basic_response_data from all groups
        all_basic_response_data = list()
        for logged_item in acc_logged_content:
            if "basic_response_data" in logged_item:
                all_basic_response_data.extend(logged_item["basic_response_data"])

        if all_basic_response_data:
            all_basic_response_df = pd.DataFrame(all_basic_response_data)
            acc_missing_df = create_missing_references_df(
                all_basic_response_df, acc_reference_df
            )
        else:
            # Fallback: if no logged content, create empty missing_df
            acc_missing_df = pd.DataFrame(
                columns=["Missing Response ID", "Response Character Count"]
            )
    else:
        # Fallback: if no logged content, create empty missing_df
        acc_missing_df = pd.DataFrame(
            columns=["Missing Response ID", "Response Character Count"]
        )

    # Create display table markdown for validation results
    if not acc_topic_summary_df.empty:
        validation_display_table = acc_topic_summary_df.copy()
        if "Summary" in validation_display_table.columns:
            validation_display_table = validation_display_table.drop("Summary", axis=1)

        # Apply text wrapping for display
        validation_display_table = validation_display_table.apply(
            lambda col: col.map(lambda x: wrap_text(x, max_text_length=max_text_length))
        )

        # Handle structured summary format
        if not _use_topic_extraction_prompts(produce_structured_summary_radio):
            if "General topic" in validation_display_table.columns:
                validation_display_table = validation_display_table.rename(
                    columns={"General topic": "Main heading"}
                )
            if "Subtopic" in validation_display_table.columns:
                validation_display_table = validation_display_table.rename(
                    columns={"Subtopic": "Subheading"}
                )
            validation_display_table_markdown = validation_display_table.to_markdown(
                index=False
            )
        else:
            validation_display_table_markdown = validation_display_table.to_markdown(
                index=False
            )
    else:
        validation_display_table_markdown = "No validation results available."

    print(
        f"Validation completed for all groups. Total tokens: {acc_input_tokens} input, {acc_output_tokens} output"
    )

    # Return the same format as wrapper_extract_topics_per_column_value
    return (
        validation_display_table_markdown,  # display_topic_table_markdown
        acc_topic_summary_df,  # master_unique_topics_df_state
        acc_topic_summary_df,  # master_unique_topics_df_state (duplicate for compatibility)
        acc_reference_df,  # master_reference_df_state
        acc_output_files,  # topic_extraction_output_files
        acc_output_files,  # text_output_file_list_state
        0,  # latest_batch_completed (reset for validation)
        [],  # log_files_output (empty for validation)
        [],  # log_files_output_list_state (empty for validation)
        acc_conversation_metadata,  # conversation_metadata_textbox
        0.0,  # estimated_time_taken_number (reset for validation)
        acc_output_files,  # deduplication_input_files
        acc_output_files,  # summarisation_input_files
        acc_topic_summary_df,  # modifiable_unique_topics_df_state
        acc_output_files,  # modification_input_files
        [],  # in_join_files (empty for validation)
        acc_missing_df,  # missing_df_state (empty for validation)
        acc_input_tokens,  # input_tokens_num
        acc_output_tokens,  # output_tokens_num
        acc_llm_calls,  # number_of_calls_num
        f"Validation completed for {len(unique_groups)} groups",  # output_messages_textbox
        acc_logged_content,  # logged_content_df
    )


def data_file_to_markdown_table(
    file_data: pd.DataFrame,
    file_name: str,
    chosen_cols: List[str],
    batch_number: int,
    batch_size: int,
    verify_titles: bool = False,
) -> Tuple[str, str, str]:
    """
    Processes a file by simplifying its content based on chosen columns and saves the result to a specified output folder.

    Parameters:
    - file_data (pd.DataFrame): Tabular data file with responses.
    - file_name (str): File name with extension.
    - chosen_cols (List[str]): A list of column names to include in the simplified file.
    - batch_number (int): The current batch number for processing.
    - batch_size (int): The number of rows to process in each batch.

    Returns:
    - Tuple[str, str, str]: A tuple containing the path to the simplified CSV file, the simplified markdown table as a string, and the file path end (used for naming the output file).
    """

    normalised_simple_markdown_table = ""
    simplified_csv_table_path = ""

    # Simplify table to just responses column and the Response reference number
    basic_response_data = get_basic_response_data(
        file_data, chosen_cols, verify_titles=verify_titles
    )

    file_len = int(len(basic_response_data))
    batch_size = int(batch_size)
    batch_number = int(batch_number)

    # Subset the data for the current batch with positional slicing so the
    # final remainder batch (e.g. 41 rows, batch size 10 → 1 row) is included.
    start_row = int(batch_number * batch_size)
    empty_batch = basic_response_data.iloc[0:0][
        ["Response ID", "Response", "Original Response ID"]
    ].copy()

    if start_row >= file_len:
        print("Start row greater than file row length")
        return (
            simplified_csv_table_path,
            normalised_simple_markdown_table,
            start_row,
            start_row,
            empty_batch,
        )
    if start_row < 0:
        raise Exception("Start row is below 0")

    end_exclusive = min(start_row + batch_size, file_len)
    end_row = end_exclusive - 1

    batch_basic_response_data = basic_response_data.iloc[start_row:end_exclusive][
        ["Response ID", "Response", "Original Response ID"]
    ].copy()

    # Now replace the reference numbers with numbers starting from 1
    batch_basic_response_data["Response ID"] = (
        batch_basic_response_data["Response ID"].astype(int) - start_row
    )

    # Remove problematic characters including control characters, special characters,
    # and angle brackets — but keep Presidio entity placeholders like <PHONE_NUMBER>.
    def _strip_special_chars_keep_presidio(value):
        if not isinstance(value, str):
            return value
        protected, placeholders = protect_presidio_placeholders(value)
        protected = re.sub(r'[\x00-\x1F\x7F]|[""<>]|\\', "", protected)
        return restore_presidio_placeholders(protected, placeholders)

    batch_basic_response_data.loc[:, "Response"] = batch_basic_response_data[
        "Response"
    ].map(_strip_special_chars_keep_presidio)
    batch_basic_response_data.loc[:, "Response"] = batch_basic_response_data[
        "Response"
    ].str.strip()  # Remove leading and trailing whitespace
    batch_basic_response_data.loc[:, "Response"] = batch_basic_response_data[
        "Response"
    ].str.replace(
        r"\s+", " ", regex=True
    )  # Replace multiple spaces with a single space
    batch_basic_response_data.loc[:, "Response"] = batch_basic_response_data[
        "Response"
    ].str.replace(
        r"\n{2,}", "\n", regex=True
    )  # Replace multiple line breaks with a single line break
    batch_basic_response_data.loc[:, "Response"] = batch_basic_response_data[
        "Response"
    ].str.slice(
        0, max_comment_character_length
    )  # Maximum 1,500 character responses

    # Remove blank and extremely short responses
    batch_basic_response_data = batch_basic_response_data.loc[
        ~(batch_basic_response_data["Response"].isnull())
        & ~(batch_basic_response_data["Response"] == "None")
        & ~(batch_basic_response_data["Response"] == " ")
        & ~(batch_basic_response_data["Response"] == ""),
        :,
    ]  # ~(batch_basic_response_data["Response"].str.len() < 5), :]

    simple_markdown_table = batch_basic_response_data[
        ["Response ID", "Response"]
    ].to_markdown(index=None)

    normalised_simple_markdown_table = normalise_string(simple_markdown_table)

    # print("normalised_simple_markdown_table:", normalised_simple_markdown_table)

    return (
        simplified_csv_table_path,
        normalised_simple_markdown_table,
        start_row,
        end_row,
        batch_basic_response_data,
    )


def replace_punctuation_with_underscore(input_string: str):
    # Create a translation table where each punctuation character maps to '_'
    translation_table = str.maketrans(string.punctuation, "_" * len(string.punctuation))

    # Translate the input string using the translation table
    return input_string.translate(translation_table)


### INITIAL TOPIC MODEL DEVELOPMENT FUNCTIONS


def clean_markdown_table(text: str):
    # Split text into lines
    lines = text.splitlines()

    # Step 1: Identify table structure and process line continuations
    table_rows = list()
    current_row = None
    table_ended = False

    for line in lines:
        stripped = line.strip()

        if table_ended:
            continue

        if not stripped:
            # Blank line after table rows: finish table; ignore trailing prose
            if current_row is not None and table_rows:
                table_rows.append(current_row)
                current_row = None
                table_ended = True
            continue

        # Check if this is a table row or alignment row
        is_table_row = "|" in stripped or stripped.startswith(":-") or ":-:" in stripped

        if is_table_row:
            # If we have a current row being built, add it to our list
            if current_row is not None:
                table_rows.append(current_row)

            # Start a new row
            current_row = stripped
        elif current_row is not None:
            # Multiline cell continuation (no pipe on this line)
            current_row += " " + stripped
        elif not table_rows:
            # Preamble before the first table row — ignore
            continue

    # Don't forget the last row
    if current_row is not None and not table_ended:
        table_rows.append(current_row)

    # Step 2: Properly format the table
    # First, determine the maximum number of columns
    max_columns = 0
    for row in table_rows:
        cells = row.split("|")
        # Account for rows that may not start/end with a pipe
        if row.startswith("|"):
            cells = cells[1:]
        if row.endswith("|"):
            cells = cells[:-1]
        max_columns = max(max_columns, len(cells))

    # Now format each row
    formatted_rows = list()
    for row in table_rows:
        # Ensure the row starts and ends with pipes
        if not row.startswith("|"):
            row = "|" + row
        if not row.endswith("|"):
            row = row + "|"

        # Split into cells
        cells = row.split("|")[1:-1]  # Remove empty entries from split

        # Ensure we have the right number of cells
        while len(cells) < max_columns:
            cells.append("")

        # Rebuild the row
        formatted_row = "|" + "|".join(cells) + "|"
        formatted_rows.append(formatted_row)

    # Step 3: Remove duplicate rows while preserving header and separator rows
    if len(formatted_rows) > 0:
        # Keep the first row (header)
        deduplicated_rows = [formatted_rows[0]]
        seen_rows = {formatted_rows[0]}  # Track seen rows

        # Check if second row is a separator (contains alignment markers)
        separator_row = None
        if len(formatted_rows) > 1:
            second_row = formatted_rows[1]
            # Check if it's a separator row (contains ":-", ":-:", or similar alignment markers)
            if ":-" in second_row or ":-:" in second_row or "-:" in second_row:
                separator_row = second_row
                deduplicated_rows.append(separator_row)
                seen_rows.add(separator_row)

        # Process data rows (skip header and separator)
        start_idx = 2 if separator_row else 1
        for row in formatted_rows[start_idx:]:
            # Only add if we haven't seen this exact row before
            if row not in seen_rows:
                deduplicated_rows.append(row)
                seen_rows.add(row)

        formatted_rows = deduplicated_rows

    # Join everything back together
    result = "\n".join(formatted_rows)

    return result


# Convert output table to markdown and then to a pandas dataframe to csv
def remove_before_last_term(input_string: str) -> str:
    # Use regex to find the last occurrence of the term
    match = re.search(r"(\| ?General topic)", input_string)
    if match:
        # Find the last occurrence by using rfind
        last_index = input_string.rfind(match.group(0))
        return input_string[last_index:]  # Return everything from the last match onward
    return input_string  # Return the original string if the term is not found


def convert_to_html_table(input_string: str, table_type: str = "Main table"):
    # Remove HTML tags from input string
    input_string = input_string.replace("<p>", "").replace("</p>", "")

    if "<table" in input_string:
        # Input is already in HTML format
        html_table = input_string
    else:
        # Input is in Markdown format
        lines = input_string.strip().split("\n")
        clean_md_text = "\n".join(
            [lines[0]] + lines[2:]
        )  # Keep header, skip separator, keep data

        # Read Markdown table into a DataFrame
        df = pd.read_csv(
            pd.io.common.StringIO(clean_md_text),
            sep="|",
            skipinitialspace=True,
            dtype={"Response ID": str},
        )

        # Ensure unique column names
        df.columns = [
            f"{col}_{i}" if df.columns.tolist().count(col) > 1 else col
            for i, col in enumerate(df.columns)
        ]

        # Convert DataFrame to HTML
        html_table = df.to_html(index=False, border=1)

    # Ensure that the HTML structure is correct
    if table_type == "Main table":
        if "<table" not in html_table:
            html_table = f"""
            <table>
                <tr>
                    <th>General topic</th>
                    <th>Subtopic</th>
                    <th>Sentiment</th>                
                    <th>Response ID</th>
                    <th>Summary</th>
                </tr>
                {html_table}
            </table>
            """
    elif table_type == "Revised topics table":
        if "<table" not in html_table:
            html_table = f"""
            <table>
                <tr>
                    <th>General topic</th>
                    <th>Subtopic</th>
                </tr>
                {html_table}
            </table>
            """
    elif table_type == "Verify titles table":
        if "<table" not in html_table:
            html_table = f"""
            <table>
                <tr>
                    <th>Response ID</th>
                    <th>Is this a suitable title</th>
                    <th>Explanation</th>
                    <th>Alternative title</th>
                </tr>
                {html_table}
            </table>
            """

    return html_table


def _normalize_parsed_table_column_name(name: object) -> str:
    return str(name).lower().strip().replace("_", " ")


# Structured-summary prompts use Main heading / Subheading; topic extraction uses
# General topic / Subtopic. Treat them as equivalent when matching parsed headers.
_PARSED_TABLE_COLUMN_ALIASES = {
    "general topic": frozenset({"general topic", "main heading"}),
    "subtopic": frozenset({"subtopic", "subheading"}),
}


def _find_parsed_table_column(df: pd.DataFrame, standard_name: str) -> str | None:
    target = _normalize_parsed_table_column_name(standard_name)
    accepted = _PARSED_TABLE_COLUMN_ALIASES.get(target, frozenset({target}))
    for col in df.columns:
        if _normalize_parsed_table_column_name(col) in accepted:
            return col
    return None


def _four_column_table_has_sentiment(
    df: pd.DataFrame, assess_sentiment: bool = True
) -> bool:
    """Distinguish 4-column tables with Sentiment (batch_size==1) from those without."""
    has_sentiment_header = _find_parsed_table_column(df, "Sentiment") is not None
    has_response_id_header = _find_parsed_table_column(df, "Response ID") is not None

    if not assess_sentiment:
        # Prompt asked for Response ID, not Sentiment. Keep ID columns even if
        # a Sentiment header is also present.
        if has_response_id_header:
            return False
        if has_sentiment_header:
            return True
    else:
        if has_sentiment_header:
            return True
        if has_response_id_header:
            return False

    if df.shape[1] < 3:
        return False
    col2 = df.iloc[:, 2].astype(str).str.strip().str.lower()
    sentiment_values = {"negative", "neutral", "positive", "not assessed"}
    if col2.empty:
        return False
    looks_like_sentiment = col2.isin(sentiment_values).mean() >= 0.5
    if not assess_sentiment and looks_like_sentiment:
        # Do not treat numeric ID cells as sentiment.
        looks_like_ids = col2.str.contains(r"\d", regex=True, na=False).mean() >= 0.5
        return not looks_like_ids
    return looks_like_sentiment


TOPIC_TABLE_EXPECTED_COLS = [
    "General topic",
    "Subtopic",
    "Sentiment",
    "Response ID",
    "Summary",
]


def _topic_table_expected_cols(include_confidence: bool = False) -> List[str]:
    cols = ["General topic", "Subtopic", "Sentiment", "Response ID"]
    if include_confidence:
        cols.append("Confidence")
    cols.append("Summary")
    return cols


def _dedupe_dataframe_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Make column labels unique so later selection/concat cannot hit reindex errors."""
    if df is None:
        return df
    if not df.columns.duplicated().any():
        return df

    seen: dict[object, int] = {}
    new_cols: list[str] = []
    for col in df.columns.tolist():
        count = seen.get(col, 0)
        if count == 0:
            new_cols.append(str(col))
        else:
            new_cols.append(f"{col}__dup{count}")
        seen[col] = count + 1
    out = df.copy()
    out.columns = new_cols
    return out


def _column_as_string_series(values: Any, length: int) -> pd.Series:
    """Coerce a column (Series or one-col DataFrame) to a clean string Series."""
    if isinstance(values, pd.DataFrame):
        values = values.iloc[:, 0]
    if not isinstance(values, pd.Series):
        values = pd.Series(values)
    series = (
        values.astype(str)
        .replace({"nan": "", "None": "", "<NA>": "", "NaT": ""})
        .fillna("")
        .astype(str)
        .reset_index(drop=True)
    )
    if len(series) < length:
        series = pd.concat(
            [series, pd.Series([""] * (length - len(series)), dtype=str)],
            ignore_index=True,
        )
    elif len(series) > length:
        series = series.iloc[:length].reset_index(drop=True)
    return series


def _column_fill_order(
    assess_sentiment: bool, include_confidence: bool = False
) -> List[str]:
    """Order unused parsed columns should fill standard fields.

    When sentiment is not requested, Response ID and Summary must be filled
    before Sentiment so topic/summary text is not consumed as a missing
    Sentiment column. Confidence sits after Response ID when requested.
    """
    cols = ["General topic", "Subtopic"]
    if assess_sentiment:
        cols.append("Sentiment")
    cols.append("Response ID")
    if include_confidence:
        cols.append("Confidence")
    cols.append("Summary")
    if not assess_sentiment:
        cols.append("Sentiment")
    return cols


def _ensure_standard_topic_table_columns(
    df: pd.DataFrame,
    batch_size_number: int,
    assess_sentiment: bool = True,
    include_confidence: bool = False,
) -> pd.DataFrame:
    """
    Force a topic-analysis table into the expected columns.

    Avoids duplicate column names (which break pd.concat with
    'Reindexing only valid with uniquely valued Index objects') and ensures
    topic/sentiment fields are strings before .str processing.
    """
    expected = _topic_table_expected_cols(include_confidence)
    if df is None or df.empty:
        return pd.DataFrame(columns=expected)

    working = _dedupe_dataframe_column_names(df.copy()).reset_index(drop=True)
    n_rows = len(working)
    mapped: dict[str, pd.Series] = {}
    used_cols: set[str] = set()

    def _is_blank_series(series: pd.Series) -> bool:
        return bool((series.astype(str).str.strip() == "").all())

    for standard_name in expected:
        found = _find_parsed_table_column(working, standard_name)
        if found is None or found in used_cols:
            continue
        candidate = _column_as_string_series(working[found], n_rows)
        # Ignore empty header matches so positional columns with real values
        # can fill the standard field instead (common with malformed tables).
        if _is_blank_series(candidate):
            continue
        mapped[standard_name] = candidate
        used_cols.add(found)

    unused_cols = [c for c in working.columns if c not in used_cols]
    for standard_name in _column_fill_order(assess_sentiment, include_confidence):
        if standard_name in mapped:
            continue
        if not unused_cols:
            break
        # When sentiment was not requested, leave Sentiment for the default
        # rather than consuming Response ID or Summary values.
        if not assess_sentiment and standard_name == "Sentiment":
            continue
        # Short/malformed tables (e.g. force-zero-shot Placeholder + Subtopic +
        # IDs) should not treat numeric response IDs as Sentiment.
        if standard_name == "Sentiment":
            candidate_vals = _column_as_string_series(working[unused_cols[0]], n_rows)
            looks_like_ids = (
                candidate_vals.str.contains(r"\d", regex=True, na=False).mean() >= 0.5
            )
            sentiment_values = {"negative", "neutral", "positive", "not assessed"}
            looks_like_sentiment = (
                candidate_vals.str.strip().str.lower().isin(sentiment_values).mean()
                >= 0.5
            )
            if looks_like_ids and not looks_like_sentiment:
                continue
        if standard_name == "Confidence":
            candidate_vals = _column_as_string_series(working[unused_cols[0]], n_rows)
            parsed = candidate_vals.map(parse_topic_confidence_value)
            looks_like_confidence = parsed.notna().mean() >= 0.5
            if not looks_like_confidence:
                continue
        col = unused_cols.pop(0)
        mapped[standard_name] = _column_as_string_series(working[col], n_rows)
        used_cols.add(col)

    default_response_id = "1" if int(batch_size_number) == 1 else ""
    defaults = {
        "General topic": "",
        "Subtopic": "",
        "Sentiment": "Not assessed",
        "Response ID": default_response_id,
        "Summary": "",
        "Confidence": "",
    }
    for standard_name in expected:
        if standard_name not in mapped:
            mapped[standard_name] = pd.Series(
                [defaults[standard_name]] * n_rows, dtype=str
            )

    return pd.DataFrame({name: mapped[name] for name in expected})


def convert_response_text_to_dataframe(
    response_text: str, table_type: str = "Main table"
):
    is_error = False
    start_of_table_response = remove_before_last_term(response_text)

    cleaned_response = clean_markdown_table(start_of_table_response)

    # Add a space after commas between numbers (e.g., "1,2" -> "1, 2")
    cleaned_response = re.sub(r"(\d),(\d)", r"\1, \2", cleaned_response)

    try:
        string_html_table = markdown.markdown(
            cleaned_response, extensions=["markdown.extensions.tables"]
        )
    except Exception as e:
        print("Unable to convert response to string_html_table due to", e)
        string_html_table = ""

    html_table = convert_to_html_table(string_html_table)

    html_buffer = StringIO(html_table)

    try:
        tables = pd.read_html(html_buffer)
        if tables:
            out_df = tables[0]  # Use the first table if available
        else:
            raise ValueError("No tables found in the provided HTML.")
            is_error = True
            out_df = pd.DataFrame()
    except Exception as e:
        print("Error when trying to parse table:", e)
        is_error = True
        out_df = pd.DataFrame()

    # Fill down blank values in General Topic/General topic column if it exists
    # Also remove markdown emphasis characters from topic columns
    if not out_df.empty:
        # Check for both possible column name variations
        general_topic_col = None
        for col in out_df.columns:
            if col.lower().strip() in ["general topic", "general_topic"]:
                general_topic_col = col
                break

        if general_topic_col is not None:
            # Fill down blank/NaN values in the General topic column
            out_df[general_topic_col] = out_df[general_topic_col].ffill()
            # Also fill empty strings if they appear after non-empty values
            # Convert empty strings to NaN temporarily for ffill, then back
            mask_empty = out_df[general_topic_col].astype(str).str.strip() == ""
            out_df.loc[mask_empty, general_topic_col] = pd.NA
            out_df[general_topic_col] = out_df[general_topic_col].ffill()
            # Convert back any remaining NA to empty string if needed
            out_df[general_topic_col] = out_df[general_topic_col].fillna("")

        # Remove markdown emphasis from General topic, Subtopic, and Sentiment columns
        for col_name in ["General topic", "Subtopic", "Sentiment"]:
            # Check for column name variations (case-insensitive, handle underscores)
            matching_col = None
            for col in out_df.columns:
                if col.lower().strip().replace("_", " ") == col_name.lower():
                    matching_col = col
                    break

            if matching_col is not None:
                # Remove markdown emphasis characters
                out_df[matching_col] = (
                    out_df[matching_col].astype(str).apply(remove_markdown_emphasis)
                )

    return out_df, is_error


def _effective_parse_batch_size(
    batch_basic_response_df: pd.DataFrame, configured_batch_size: int
) -> int:
    """Use the actual number of responses in this batch when parsing LLM tables.

    Remainder batches (e.g. 41 rows with batch size 10 → last batch of 1) must
    not inherit the configured batch size. Otherwise blank Response IDs are
    dropped and references are not forced to the single row, so that last
    response never appears in the outputs.
    """
    if (
        isinstance(batch_basic_response_df, pd.DataFrame)
        and not batch_basic_response_df.empty
    ):
        return int(len(batch_basic_response_df))
    return int(configured_batch_size)


def _is_positive_response_id(value: object) -> bool:
    try:
        return int(float(value)) > 0
    except (TypeError, ValueError):
        return False


def _series_id_as_int_string(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def _lookup_original_response_id(
    ref: object,
    batch_basic_response_df: pd.DataFrame,
    start_row: int,
    batch_size_number: int,
) -> object | None:
    """Map an LLM Response ID to Original Response ID. Never returns 0."""
    try:
        ref_int = int(float(str(ref).strip()))
    except (TypeError, ValueError):
        return None
    if ref_int <= 0:
        return None

    if (
        isinstance(batch_basic_response_df, pd.DataFrame)
        and not batch_basic_response_df.empty
    ):
        ref_str = str(ref_int)
        if "Response ID" in batch_basic_response_df.columns:
            matches = batch_basic_response_df.loc[
                _series_id_as_int_string(batch_basic_response_df["Response ID"])
                == ref_str,
                "Original Response ID",
            ]
            if not matches.empty and _is_positive_response_id(matches.iloc[0]):
                return matches.iloc[0]

        if "Original Response ID" in batch_basic_response_df.columns:
            matches = batch_basic_response_df.loc[
                _series_id_as_int_string(
                    batch_basic_response_df["Original Response ID"]
                )
                == ref_str,
                "Original Response ID",
            ]
            if not matches.empty and _is_positive_response_id(matches.iloc[0]):
                return matches.iloc[0]

        # Batch-relative ID that did not match due to dtype quirks
        if 1 <= ref_int <= int(batch_size_number) and ref_int <= len(
            batch_basic_response_df
        ):
            original_id = batch_basic_response_df.iloc[ref_int - 1][
                "Original Response ID"
            ]
            if _is_positive_response_id(original_id):
                return original_id
        return None

    computed = ref_int + int(start_row)
    if computed > 0:
        return computed
    return None


def write_llm_output_and_logs(
    response_text: str,
    whole_conversation: List[str],
    all_metadata_content: List[str],
    batch_file_path_details: str,
    start_row: int,
    end_row: int,
    model_choice_clean: str,
    log_files_output_paths: List[str],
    existing_reference_df: pd.DataFrame,
    existing_topics_df: pd.DataFrame,
    batch_size_number: int,
    batch_basic_response_df: pd.DataFrame,
    group_name: str = "All",
    produce_structured_summary_radio: str = "No",
    return_logs: bool = False,
    output_folder: str = OUTPUT_FOLDER,
    sentiment_checkbox: str = "Negative, Neutral, or Positive",
    force_zero_shot_radio: str = "No",
    include_topic_confidence_radio: str = "Yes" if INCLUDE_TOPIC_CONFIDENCE else "No",
) -> Tuple:
    """
    Writes the output of the large language model requests and logs to files.

    Parameters:
    - response_text (str): The text of the response from the model.
    - whole_conversation (List[str]): A list of strings representing the complete conversation including prompts and responses.
    - all_metadata_content (List[str]): A list of strings representing metadata about the whole conversation.
    - batch_file_path_details (str): String containing details for constructing batch-specific file paths.
    - start_row (int): Start row of the current batch.
    - end_row (int): End row of the current batch.
    - model_choice_clean (str): The cleaned model choice string.
    - log_files_output_paths (List[str]): A list of paths to the log files.
    - existing_reference_df (pd.DataFrame): The existing reference dataframe mapping response numbers to topics.
    - existing_topics_df (pd.DataFrame): The existing unique topics dataframe.
    - batch_size_number (int): The size of batches in terms of number of responses.
    - batch_basic_response_df (pd.DataFrame): The dataframe that contains the response data.
    - group_name (str, optional): The name of the current group.
    - produce_structured_summary_radio (str, optional): Whether the option to produce structured summaries has been selected.
    - return_logs (bool): A boolean indicating if logs should be returned. Defaults to False.
    - output_folder (str): The name of the folder where output files are saved.
    - sentiment_checkbox (str, optional): Sentiment analysis option. When
      "Do not assess sentiment", 4-column tables are treated as having
      Response ID rather than Sentiment.
    - force_zero_shot_radio (str, optional): When "Yes", overwrite General topic
      to 'Not assessed' if the model ignored the Placeholder instruction.
    - include_topic_confidence_radio (str, optional): When "Yes", expect and
      retain a Confidence column (0-1) on each assignment row.
    """
    topic_summary_df_out_path = list()
    topic_table_out_path = "topic_table_error.csv"
    reference_table_out_path = "reference_table_error.csv"
    topic_summary_df_out_path = "unique_topic_table_error.csv"
    topic_with_response_df = pd.DataFrame(
        columns=[
            "General topic",
            "Subtopic",
            "Sentiment",
            "Response ID",
            "Summary",
        ]
    )
    out_reference_df = pd.DataFrame(
        columns=[
            "Response ID",
            "General topic",
            "Subtopic",
            "Sentiment",
            "Summary",
            "Start row of group",
        ]
    )
    out_topic_summary_df = pd.DataFrame(
        columns=["General topic", "Subtopic", "Sentiment"]
    )
    is_error = False  # If there was an error in parsing, return boolean saying error
    batch_size_number = _effective_parse_batch_size(
        batch_basic_response_df, batch_size_number
    )

    if not _use_topic_extraction_prompts(produce_structured_summary_radio):
        existing_topics_df.rename(
            columns={"Main heading": "General topic", "Subheading": "Subtopic"},
            inplace=True,
            errors="ignore",
        )
        existing_reference_df.rename(
            columns={"Main heading": "General topic", "Subheading": "Subtopic"},
            inplace=True,
            errors="ignore",
        )
        topic_with_response_df.rename(
            columns={"Main heading": "General topic", "Subheading": "Subtopic"},
            inplace=True,
            errors="ignore",
        )
        out_reference_df.rename(
            columns={"Main heading": "General topic", "Subheading": "Subtopic"},
            inplace=True,
            errors="ignore",
        )
        out_topic_summary_df.rename(
            columns={"Main heading": "General topic", "Subheading": "Subtopic"},
            inplace=True,
            errors="ignore",
        )

    # Convert conversation to string and add to log outputs
    whole_conversation_str = "\n".join(whole_conversation)
    all_metadata_content_str = "\n".join(all_metadata_content)
    start_row_reported = int(start_row) + 1

    # Need to reduce output file names as full length files may be too long
    model_choice_clean_short = clean_column_name(
        model_choice_clean, max_length=20, front_characters=False
    )

    row_number_string_start = f"Rows {start_row_reported} to {end_row + 1}: "

    if output_debug_files == "True" and return_logs is True:
        whole_conversation_path = safe_output_file_path(
            output_folder,
            (
                batch_file_path_details
                + "_full_conversation_"
                + model_choice_clean_short
                + ".txt"
            ),
            allowed_root=OUTPUT_FOLDER,
        )
        whole_conversation_path_meta = safe_output_file_path(
            output_folder,
            (
                batch_file_path_details
                + "_metadata_"
                + model_choice_clean_short
                + ".txt"
            ),
            allowed_root=OUTPUT_FOLDER,
        )
        with open(
            whole_conversation_path, "w", encoding="utf-8-sig", errors="replace"
        ) as f:
            f.write(whole_conversation_str)
        with open(
            whole_conversation_path_meta, "w", encoding="utf-8-sig", errors="replace"
        ) as f:
            f.write(all_metadata_content_str)
        log_files_output_paths.append(whole_conversation_path_meta)

    # Check if response is "No change" - if so, return input dataframes
    stripped_response = response_text.strip()

    if stripped_response.lower().startswith("no change"):
        print("LLM response indicates no changes needed, returning input dataframes")

        # For "No change" responses, we need to return the existing dataframes
        # but we still need to process them through the same logic as normal processing

        # Create empty topic_with_response_df since no new topics were generated
        if not _use_topic_extraction_prompts(produce_structured_summary_radio):
            topic_with_response_df = pd.DataFrame(
                columns=[
                    "Main heading",
                    "Subheading",
                    "Sentiment",
                    "Response ID",
                    "Summary",
                ]
            )
        else:
            topic_with_response_df = pd.DataFrame(
                columns=[
                    "General topic",
                    "Subtopic",
                    "Sentiment",
                    "Response ID",
                    "Summary",
                ]
            )

        # For "No change", we return the existing dataframes as-is (they already contain all the data)
        # This is equivalent to the normal processing where new_reference_df would be empty
        out_reference_df = existing_reference_df.copy()
        out_topic_summary_df = existing_topics_df.copy()

        # Set up output file paths
        topic_table_out_path = (
            output_folder
            + batch_file_path_details
            + "_topic_table_"
            + model_choice_clean_short
            + ".csv"
        )
        reference_table_out_path = (
            output_folder
            + batch_file_path_details
            + "_reference_table_"
            + model_choice_clean_short
            + ".csv"
        )
        topic_summary_df_out_path = (
            output_folder
            + batch_file_path_details
            + "_unique_topics_"
            + model_choice_clean_short
            + ".csv"
        )

        # Return the existing dataframes (no changes needed)
        return (
            topic_table_out_path,
            reference_table_out_path,
            topic_summary_df_out_path,
            topic_with_response_df,
            out_reference_df,
            out_topic_summary_df,
            batch_file_path_details,
            is_error,
            False,  # has_incomplete_output
        )

    # Convert response text to a markdown table
    try:
        topic_with_response_df, is_error = convert_response_text_to_dataframe(
            response_text
        )
    except Exception as e:
        print("Error in parsing markdown table from response text:", e)

        return (
            topic_table_out_path,
            reference_table_out_path,
            topic_summary_df_out_path,
            topic_with_response_df,
            out_reference_df,
            out_topic_summary_df,
            batch_file_path_details,
            is_error,
            False,  # has_incomplete_output
        )

    # Check if the parsed dataframe has an unexpected shape (incomplete / malformed)
    # This will be used to trigger a retry of the LLM call
    has_incomplete_output = False
    parsed_column_count = (
        topic_with_response_df.shape[1] if not topic_with_response_df.empty else 0
    )
    assess_sentiment = _assess_sentiment(sentiment_checkbox)
    include_confidence = _include_topic_confidence(include_topic_confidence_radio)
    # Structured summaries are prompted for 3 columns: Main heading, Subheading, Summary
    valid_column_counts = {4, 5}
    if not _use_topic_extraction_prompts(produce_structured_summary_radio):
        valid_column_counts.add(3)
    if include_confidence:
        valid_column_counts.add(6)
    if not is_error and not topic_with_response_df.empty:
        # Valid topic tables are 4 or 5 columns (6 when confidence is requested);
        # structured summaries are valid with 3 columns.
        if parsed_column_count < 3 or parsed_column_count not in valid_column_counts:
            has_incomplete_output = True
    has_sentiment_header = (
        _find_parsed_table_column(topic_with_response_df, "Sentiment") is not None
    )
    has_response_id_header = (
        _find_parsed_table_column(topic_with_response_df, "Response ID") is not None
    )

    # If the table has 5 columns, rename them
    # Rename columns to ensure consistent use of data frames later in code
    if topic_with_response_df.shape[1] == 3 and (
        not _use_topic_extraction_prompts(produce_structured_summary_radio)
        or (
            _find_parsed_table_column(topic_with_response_df, "Summary") is not None
            and _find_parsed_table_column(topic_with_response_df, "Response ID") is None
            and not has_sentiment_header
        )
    ):
        # Main heading / Subheading / Summary (structured summary), or equivalent.
        # Must map Summary before _ensure_standard_topic_table_columns so summary
        # text is not consumed as Sentiment or Response ID.
        rename_map = {}
        for standard_name in ["General topic", "Subtopic", "Summary"]:
            found_col = _find_parsed_table_column(topic_with_response_df, standard_name)
            if found_col is not None:
                rename_map[found_col] = standard_name
        if len(rename_map) < 3:
            rename_map.update(
                {
                    topic_with_response_df.columns[0]: "General topic",
                    topic_with_response_df.columns[1]: "Subtopic",
                    topic_with_response_df.columns[2]: "Summary",
                }
            )
        topic_with_response_df = topic_with_response_df.rename(columns=rename_map)
        topic_with_response_df["Sentiment"] = pd.Series(
            ["Not assessed"] * len(topic_with_response_df), dtype=str
        )
    elif topic_with_response_df.shape[1] == 5:
        if include_confidence and not assess_sentiment:
            has_confidence_header = (
                _find_parsed_table_column(topic_with_response_df, "Confidence")
                is not None
            )
            if not has_confidence_header and not has_response_id_header:
                new_column_names = {
                    topic_with_response_df.columns[0]: "General topic",
                    topic_with_response_df.columns[1]: "Subtopic",
                    topic_with_response_df.columns[2]: "Response ID",
                    topic_with_response_df.columns[3]: "Confidence",
                    topic_with_response_df.columns[4]: "Summary",
                }
                topic_with_response_df = topic_with_response_df.rename(
                    columns=new_column_names
                )
            topic_with_response_df["Sentiment"] = pd.Series(
                ["Not assessed"] * len(topic_with_response_df), dtype=str
            )
        elif not assess_sentiment and not has_sentiment_header:
            # Prompt asked for 4 columns; a 5th is usually a trailing empty cell.
            # Do not treat column 3 as Sentiment or Response ID values are lost.
            if not has_response_id_header:
                new_column_names = {
                    topic_with_response_df.columns[0]: "General topic",
                    topic_with_response_df.columns[1]: "Subtopic",
                    topic_with_response_df.columns[2]: "Response ID",
                    topic_with_response_df.columns[3]: "Summary",
                }
                topic_with_response_df = topic_with_response_df.rename(
                    columns=new_column_names
                )
            topic_with_response_df["Sentiment"] = pd.Series(
                ["Not assessed"] * len(topic_with_response_df), dtype=str
            )
        else:
            new_column_names = {
                topic_with_response_df.columns[0]: "General topic",
                topic_with_response_df.columns[1]: "Subtopic",
                topic_with_response_df.columns[2]: "Sentiment",
                topic_with_response_df.columns[3]: "Response ID",
                topic_with_response_df.columns[4]: "Summary",
            }
            topic_with_response_df = topic_with_response_df.rename(
                columns=new_column_names
            )
    elif topic_with_response_df.shape[1] == 4:
        if _four_column_table_has_sentiment(
            topic_with_response_df, assess_sentiment=assess_sentiment
        ):
            # batch_size==1: General topic, Subtopic, Sentiment, Summary (no Response ID)
            rename_map = {}
            for standard_name in [
                "General topic",
                "Subtopic",
                "Sentiment",
                "Summary",
            ]:
                found_col = _find_parsed_table_column(
                    topic_with_response_df, standard_name
                )
                if found_col is not None:
                    rename_map[found_col] = standard_name
            if len(rename_map) < 4:
                rename_map.update(
                    {
                        topic_with_response_df.columns[0]: "General topic",
                        topic_with_response_df.columns[1]: "Subtopic",
                        topic_with_response_df.columns[2]: "Sentiment",
                        topic_with_response_df.columns[3]: "Summary",
                    }
                )
            topic_with_response_df = topic_with_response_df.rename(columns=rename_map)
            topic_with_response_df["Response ID"] = pd.Series(
                ["1"] * len(topic_with_response_df), dtype=str
            )
        else:
            # 4-column case without Sentiment (Response ID present instead)
            if has_response_id_header:
                rename_map = {}
                for standard_name in [
                    "General topic",
                    "Subtopic",
                    "Response ID",
                    "Summary",
                ]:
                    found_col = _find_parsed_table_column(
                        topic_with_response_df, standard_name
                    )
                    if found_col is not None:
                        rename_map[found_col] = standard_name
                if len(rename_map) == 4:
                    topic_with_response_df = topic_with_response_df.rename(
                        columns=rename_map
                    )
                else:
                    new_column_names = {
                        topic_with_response_df.columns[0]: "General topic",
                        topic_with_response_df.columns[1]: "Subtopic",
                        topic_with_response_df.columns[2]: "Response ID",
                        topic_with_response_df.columns[3]: "Summary",
                    }
                    topic_with_response_df = topic_with_response_df.rename(
                        columns=new_column_names
                    )
            else:
                new_column_names = {
                    topic_with_response_df.columns[0]: "General topic",
                    topic_with_response_df.columns[1]: "Subtopic",
                    topic_with_response_df.columns[2]: "Response ID",
                    topic_with_response_df.columns[3]: "Summary",
                }
                topic_with_response_df = topic_with_response_df.rename(
                    columns=new_column_names
                )
            topic_with_response_df["Sentiment"] = pd.Series(
                ["Not assessed"] * len(topic_with_response_df), dtype=str
            )
    elif include_confidence and topic_with_response_df.shape[1] == 6:
        rename_map = {}
        for standard_name in _topic_table_expected_cols(True):
            found_col = _find_parsed_table_column(topic_with_response_df, standard_name)
            if found_col is not None:
                rename_map[found_col] = standard_name
        if len(rename_map) < 6:
            rename_map.update(
                {
                    topic_with_response_df.columns[0]: "General topic",
                    topic_with_response_df.columns[1]: "Subtopic",
                    topic_with_response_df.columns[2]: "Sentiment",
                    topic_with_response_df.columns[3]: "Response ID",
                    topic_with_response_df.columns[4]: "Confidence",
                    topic_with_response_df.columns[5]: "Summary",
                }
            )
        topic_with_response_df = topic_with_response_df.rename(columns=rename_map)
    else:
        # Something went wrong with the table output; repair best-effort for
        # exhausted-retry fallback, and flag incomplete so the caller can retry.
        print(
            "Table output has wrong number of columns "
            f"({parsed_column_count}), repairing to standard schema"
        )

    # Always normalise to the five expected unique string columns. This prevents
    # duplicate-name collisions from positional renames (e.g. renaming col0 to
    # "General topic" when another column is already named that), which previously
    # caused: Reindexing only valid with uniquely valued Index objects.
    topic_with_response_df = _ensure_standard_topic_table_columns(
        topic_with_response_df,
        batch_size_number,
        assess_sentiment=assess_sentiment,
        include_confidence=include_confidence,
    )
    if _use_topic_extraction_prompts(produce_structured_summary_radio):
        topic_with_response_df = apply_forced_unassessed_general_topics(
            topic_with_response_df, force_zero_shot_radio
        )

    # Fill in NA rows with values from above (topics seem to be included only on one row).
    # Do not forward-fill Confidence so missing scores stay blank.
    fill_cols = [col for col in topic_with_response_df.columns if col != "Confidence"]
    if fill_cols:
        topic_with_response_df[fill_cols] = topic_with_response_df[fill_cols].ffill()

    # Ensure we have a valid DataFrame with the expected columns before processing
    if topic_with_response_df.empty:
        # If DataFrame is empty, create a minimal valid structure
        topic_with_response_df = pd.DataFrame(
            columns=_topic_table_expected_cols(include_confidence)
        )

    # For instances where you end up with float values in Response ID
    # Ensure we're working with a Series by using iloc if needed
    if (
        "Response ID" in topic_with_response_df.columns
        and not topic_with_response_df.empty
    ):
        # Handle case where column access might return DataFrame (e.g., duplicate column names)
        try:
            response_ref_series = topic_with_response_df["Response ID"]
            # If it's a DataFrame (due to duplicate columns), take first column
            if isinstance(response_ref_series, pd.DataFrame):
                response_ref_series = response_ref_series.iloc[:, 0]
            topic_with_response_df["Response ID"] = (
                response_ref_series.astype(str)
                .str.replace(".0", "", regex=False)
                .replace({"nan": "", "None": "", "<NA>": ""})
            )
        except Exception as e:
            print(f"Warning: Error processing Response ID column: {e}")
            # Fallback: create a simple Series
            topic_with_response_df["Response ID"] = _column_as_string_series(
                topic_with_response_df["Response ID"], len(topic_with_response_df)
            )

    # Strip and lower case topic names to remove issues where model is randomly capitalising topics/sentiment
    # Also remove markdown emphasis characters
    # Ensure we're working with Series, not DataFrames
    for col_name in ["General topic", "Subtopic", "Sentiment"]:
        if (
            col_name in topic_with_response_df.columns
            and not topic_with_response_df.empty
        ):
            try:
                col_series = _column_as_string_series(
                    topic_with_response_df[col_name], len(topic_with_response_df)
                )
                # Remove markdown emphasis, then strip, lower, and capitalize
                topic_with_response_df[col_name] = (
                    col_series.apply(remove_markdown_emphasis)
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .str.capitalize()
                )
            except Exception as e:
                print(f"Warning: Error processing {col_name} column: {e}")
                # Fallback: just convert to string and remove markdown emphasis
                try:
                    col_series = _column_as_string_series(
                        topic_with_response_df[col_name], len(topic_with_response_df)
                    )
                    topic_with_response_df[col_name] = col_series.apply(
                        remove_markdown_emphasis
                    ).astype(str)
                except Exception as e2:
                    print(f"Warning: Fallback also failed for {col_name} column: {e2}")

    topic_table_out_path = (
        output_folder
        + batch_file_path_details
        + "_topic_table_"
        + model_choice_clean_short
        + ".csv"
    )

    # Table to map references to topics
    reference_data = list()
    existing_reference_numbers = False

    batch_basic_response_df["Response ID"] = batch_basic_response_df[
        "Response ID"
    ].astype(str)
    batch_size_number = int(batch_size_number)

    # Handle blank Response ID: remove rows if batch_size > 1, set to "1" if batch_size == 1
    # Skip this processing when producing structured summaries, as they don't have Response ID column
    if (
        _use_topic_extraction_prompts(produce_structured_summary_radio)
        and "Response ID" in topic_with_response_df.columns
        and not topic_with_response_df.empty
    ):
        # Convert Response ID to string and identify blank entries
        topic_with_response_df["Response ID"] = topic_with_response_df[
            "Response ID"
        ].astype(str)

        # Identify rows with invalid Response ID
        # For batch_size > 1: blank, "nan", contains no digits, or contains "0"
        # For batch_size == 1: only blank or "nan" (will be set to "1")
        blank_or_invalid_mask = (
            topic_with_response_df["Response ID"].str.strip() == ""
        ) | (topic_with_response_df["Response ID"].str.lower() == "nan")

        if batch_size_number > 1:
            # Also check for non-numeric characters (no digits) or "0" when batch_size > 1
            no_digits_mask = ~topic_with_response_df["Response ID"].str.contains(
                r"\d", regex=True, na=False
            )
            contains_zero_mask = topic_with_response_df["Response ID"].str.contains(
                r"\b0\b", regex=True, na=False
            )

            # Combine all invalid conditions for batch_size > 1
            invalid_mask = blank_or_invalid_mask | no_digits_mask | contains_zero_mask

            if invalid_mask.any():
                rows_removed = invalid_mask.sum()
                print(
                    f"Removing {rows_removed} row(s) with invalid Response ID "
                    f"(blank, non-numeric, or '0' when batch_size > 1)"
                )
                topic_with_response_df = topic_with_response_df[~invalid_mask].copy()
        else:
            # For batch_size == 1, only handle blank/nan (set to "1")
            if blank_or_invalid_mask.any():
                rows_updated = blank_or_invalid_mask.sum()
                print(
                    f"Setting {rows_updated} blank Response ID(s) to '1' (batch_size == 1)"
                )
                topic_with_response_df.loc[blank_or_invalid_mask, "Response ID"] = "1"

    # Iterate through each row in the original DataFrame
    for index, row in topic_with_response_df.iterrows():
        references_raw = (
            str(row["Response ID"])
            if "Response ID" in row.index and pd.notna(row["Response ID"])
            else ""
        )
        references = re.findall(r"\d+", references_raw)

        if batch_size_number == 1:
            references = ["1"]

        topic = row["General topic"] if pd.notna(row.get("General topic", "")) else ""
        subtopic = row["Subtopic"] if pd.notna(row.get("Subtopic", "")) else ""
        sentiment = row["Sentiment"] if pd.notna(row.get("Sentiment", "")) else ""
        summary = row["Summary"] if pd.notna(row.get("Summary", "")) else ""
        confidence_value = None
        if include_confidence:
            confidence_value = parse_topic_confidence_value(row.get("Confidence", None))

        # If the reference response column is very long, and there's nothing in the summary column, assume that the summary was put in the reference column
        if not summary and (len(references_raw) > 30):
            summary = references_raw

        if _use_topic_extraction_prompts(produce_structured_summary_radio):
            summary = row_number_string_start + summary

        resolved_ids = []
        seen_ids = set()
        for ref in references:
            response_ref_no = _lookup_original_response_id(
                ref,
                batch_basic_response_df,
                start_row,
                batch_size_number,
            )
            if response_ref_no is None:
                print(f"Response ID '{ref}' not found in the DataFrame.")
                continue
            id_key = str(int(float(response_ref_no)))
            if id_key in seen_ids:
                continue
            seen_ids.add(id_key)
            resolved_ids.append(response_ref_no)

        if (
            not resolved_ids
            and batch_size_number == 1
            and isinstance(batch_basic_response_df, pd.DataFrame)
            and not batch_basic_response_df.empty
        ):
            fallback_id = batch_basic_response_df["Original Response ID"].iloc[0]
            if _is_positive_response_id(fallback_id):
                resolved_ids = [fallback_id]

        # Structured summaries omit Response ID; attach each heading summary to
        # every response in the current batch so rows are not dropped.
        if (
            not resolved_ids
            and not _use_topic_extraction_prompts(produce_structured_summary_radio)
            and isinstance(batch_basic_response_df, pd.DataFrame)
            and not batch_basic_response_df.empty
            and "Original Response ID" in batch_basic_response_df.columns
        ):
            for fallback_id in batch_basic_response_df["Original Response ID"].tolist():
                if not _is_positive_response_id(fallback_id):
                    continue
                id_key = str(int(float(fallback_id)))
                if id_key in seen_ids:
                    continue
                seen_ids.add(id_key)
                resolved_ids.append(fallback_id)

        if not resolved_ids:
            print("Skipping topic row with no valid Response ID")
            continue

        existing_reference_numbers = True
        for response_ref_no in resolved_ids:
            assignment_row = {
                "Response ID": str(response_ref_no),
                "General topic": topic,
                "Subtopic": subtopic,
                "Sentiment": sentiment,
                "Summary": summary,
                "Start row of group": start_row_reported,
            }
            if include_confidence:
                assignment_row["Confidence"] = confidence_value
            reference_data.append(assignment_row)

    # Create a new DataFrame from the reference data
    if reference_data:
        new_reference_df = pd.DataFrame(reference_data)
    else:
        empty_reference_cols = [
            "Response ID",
            "General topic",
            "Subtopic",
            "Sentiment",
            "Summary",
            "Start row of group",
        ]
        if include_confidence:
            empty_reference_cols.insert(4, "Confidence")
        new_reference_df = pd.DataFrame(columns=empty_reference_cols)

    # Ensure new_reference_df has all required columns
    required_cols = [
        "Response ID",
        "General topic",
        "Subtopic",
        "Sentiment",
        "Summary",
        "Start row of group",
    ]
    if include_confidence:
        required_cols.insert(4, "Confidence")
    for col in required_cols:
        if col not in new_reference_df.columns:
            new_reference_df[col] = ""

    # Append on old reference data
    if not new_reference_df.empty:
        # Reset index to avoid reindexing errors with duplicate indices
        new_reference_df = new_reference_df.reset_index(drop=True)
        if not existing_reference_df.empty:
            existing_reference_df = existing_reference_df.reset_index(drop=True)
            # Ensure existing_reference_df also has all required columns
            for col in required_cols:
                if col not in existing_reference_df.columns:
                    existing_reference_df[col] = ""
        out_reference_df = pd.concat(
            [new_reference_df, existing_reference_df], ignore_index=True
        ).dropna(how="all")
    else:
        out_reference_df = (
            existing_reference_df.copy()
            if not existing_reference_df.empty
            else new_reference_df
        ).reset_index(drop=True)
        # Ensure out_reference_df has all required columns
        for col in required_cols:
            if col not in out_reference_df.columns:
                out_reference_df[col] = ""

    # Response ID 0 is a placeholder and does not exist in source data
    if not out_reference_df.empty and "Response ID" in out_reference_df.columns:
        numeric_ids = pd.to_numeric(out_reference_df["Response ID"], errors="coerce")
        out_reference_df = out_reference_df.loc[numeric_ids.fillna(0) > 0].copy()

    assignment_keys = ["Response ID", "General topic", "Subtopic", "Sentiment"]
    # Remove duplicate Response ID for the same topic. When confidence is on,
    # keep the highest score.
    if not out_reference_df.empty and "Response ID" in out_reference_df.columns:
        if include_confidence and "Confidence" in out_reference_df.columns:
            out_reference_df["_confidence_sort"] = out_reference_df["Confidence"].map(
                parse_topic_confidence_value
            )
            out_reference_df.sort_values(
                "_confidence_sort",
                ascending=False,
                na_position="last",
                inplace=True,
            )
            out_reference_df.drop(columns=["_confidence_sort"], inplace=True)
        out_reference_df.drop_duplicates(assignment_keys, inplace=True)

    # Try converting response references column to int, keep as string if fails
    if (
        existing_reference_numbers is True
        and not out_reference_df.empty
        and "Response ID" in out_reference_df.columns
    ):
        try:
            out_reference_df["Response ID"] = (
                out_reference_df["Response ID"].astype(float).astype(int)
            )
        except Exception as e:
            print("Could not convert Response ID column to integer due to", e)

    # Only sort if out_reference_df is not empty and has the required columns
    if not out_reference_df.empty and "Response ID" in out_reference_df.columns:
        out_reference_df.sort_values(
            [
                "Start row of group",
                "Response ID",
                "General topic",
                "Subtopic",
                "Sentiment",
            ],
            inplace=True,
        )

    # Each topic should only be associated with each individual response once
    out_reference_df.drop_duplicates(assignment_keys, inplace=True)
    out_reference_df["Group"] = group_name

    # Save the new DataFrame to CSV
    reference_table_out_path = (
        output_folder
        + batch_file_path_details
        + "_reference_table_"
        + model_choice_clean_short
        + ".csv"
    )

    # Table of all unique topics with descriptions
    new_topic_summary_df = topic_with_response_df.loc[
        :, ["General topic", "Subtopic", "Sentiment"]
    ].copy()
    # Guard against any residual duplicate labels before concat
    new_topic_summary_df = new_topic_summary_df.loc[
        :, ~new_topic_summary_df.columns.duplicated()
    ].reset_index(drop=True)

    # new_topic_summary_df = new_topic_summary_df.rename(
    #     columns={
    #         new_topic_summary_df.columns[0]: "General topic",
    #         new_topic_summary_df.columns[1]: "Subtopic",
    #         new_topic_summary_df.columns[2]: "Sentiment",
    #     }
    # )

    # Join existing and new unique topics
    # Reset index to avoid reindexing errors with duplicate indices
    if not existing_topics_df.empty:
        existing_topics_df = _dedupe_dataframe_column_names(
            existing_topics_df
        ).reset_index(drop=True)
    out_topic_summary_df = pd.concat(
        [new_topic_summary_df, existing_topics_df], ignore_index=True
    ).dropna(how="all")

    if out_topic_summary_df.shape[1] >= 3:
        out_topic_summary_df = out_topic_summary_df.rename(
            columns={
                out_topic_summary_df.columns[0]: "General topic",
                out_topic_summary_df.columns[1]: "Subtopic",
                out_topic_summary_df.columns[2]: "Sentiment",
            }
        )
    out_topic_summary_df = _dedupe_dataframe_column_names(out_topic_summary_df)

    # print("out_topic_summary_df:", out_topic_summary_df)

    out_topic_summary_df = (
        out_topic_summary_df.drop_duplicates(["General topic", "Subtopic", "Sentiment"])
        .drop(["Number of responses", "Summary"], axis=1, errors="ignore")
        .reset_index(drop=True)
    )

    # Get count of rows that refer to particular topics
    # Only do this if out_reference_df is not empty and has the required columns
    if not out_reference_df.empty and "Response ID" in out_reference_df.columns:
        # Helper function to join unique summaries, preventing duplicates
        def join_unique_summaries(x):
            """Join unique summaries, handling both formats with and without '<br>' separators."""
            unique_summaries = []
            seen = set()
            for s in x:
                if pd.notna(s):  # Skip NaN values
                    # Convert to string and strip whitespace
                    s_str = str(s).strip()
                    if s_str:  # Skip empty strings
                        # If summary already contains <br> separators, split and deduplicate segments
                        if "<br>" in s_str or " <br> " in s_str:
                            # Split by <br> tags
                            segments = re.split(r"<br>| <br> ", s_str)
                            segments = [seg.strip() for seg in segments if seg.strip()]
                            # Add unique segments
                            for segment in segments:
                                if segment and segment not in seen:
                                    seen.add(segment)
                                    unique_summaries.append(segment)
                        else:
                            # Single summary, add if not seen
                            if s_str not in seen:
                                seen.add(s_str)
                                unique_summaries.append(s_str)
            return " <br> ".join(unique_summaries) if unique_summaries else ""

        reference_counts = (
            out_reference_df.groupby(["General topic", "Subtopic", "Sentiment"])
            .agg(
                {
                    "Response ID": "size",  # Count the number of references
                    "Summary": join_unique_summaries,  # Join unique summaries only
                }
            )
            .reset_index()
        )
        # Rename the aggregated column to avoid merge conflicts
        reference_counts = reference_counts.rename(
            columns={"Response ID": "Number of responses"}
        )

        # Drop any existing "Response ID" or "Number of responses" columns from out_topic_summary_df
        # to avoid duplicate columns after merge
        out_topic_summary_df = out_topic_summary_df.drop(
            ["Response ID", "Number of responses"], axis=1, errors="ignore"
        )

        # Join the counts to existing_topic_summary_df
        out_topic_summary_df = out_topic_summary_df.merge(
            reference_counts, how="left", on=["General topic", "Subtopic", "Sentiment"]
        )

        # Fill NaN values with 0 for Number of responses
        if "Number of responses" in out_topic_summary_df.columns:
            out_topic_summary_df["Number of responses"] = (
                out_topic_summary_df["Number of responses"].fillna(0).astype(int)
            )
            out_topic_summary_df = out_topic_summary_df.sort_values(
                "Number of responses", ascending=False
            )
        else:
            # If merge didn't add the column, add it with default values
            out_topic_summary_df["Number of responses"] = 0
    else:
        # If out_reference_df is empty or missing Response ID, add default column
        out_topic_summary_df["Number of responses"] = 0
        if "Summary" not in out_topic_summary_df.columns:
            out_topic_summary_df["Summary"] = ""

    out_topic_summary_df["Group"] = group_name

    if _use_topic_extraction_prompts(produce_structured_summary_radio):
        topic_with_response_df = apply_forced_unassessed_general_topics(
            topic_with_response_df, force_zero_shot_radio
        )
        out_reference_df = apply_forced_unassessed_general_topics(
            out_reference_df, force_zero_shot_radio
        )
        out_topic_summary_df = apply_forced_unassessed_general_topics(
            out_topic_summary_df, force_zero_shot_radio
        )

    if SKIP_ALL_SUMMARISATION:
        topic_with_response_df = blank_summary_columns(topic_with_response_df)
        out_reference_df = blank_summary_columns(out_reference_df)
        if "Summary" in out_topic_summary_df.columns:
            out_topic_summary_df = blank_summary_columns(out_topic_summary_df)

    topic_summary_df_out_path = (
        output_folder
        + batch_file_path_details
        + "_unique_topics_"
        + model_choice_clean_short
        + ".csv"
    )

    return (
        topic_table_out_path,
        reference_table_out_path,
        topic_summary_df_out_path,
        topic_with_response_df,
        out_reference_df,
        out_topic_summary_df,
        batch_file_path_details,
        is_error,
        has_incomplete_output,
    )


def _reference_table_has_topic_assignments(
    reference_df: pd.DataFrame | None,
) -> bool:
    """True when the reference table has at least one assigned response row."""
    if reference_df is None or reference_df.empty:
        return False
    if "Response ID" not in reference_df.columns:
        return False
    numeric_ids = pd.to_numeric(reference_df["Response ID"], errors="coerce")
    return bool((numeric_ids.fillna(0) > 0).any())


def _guardrail_no_assignments_ui_text(
    rejected_batch_count: int,
    total_batches: int | None,
) -> Tuple[str, str]:
    """User-facing text when guardrails left no topic assignments (markdown, plain)."""
    total_batches_int = int(total_batches) if total_batches else None
    if total_batches_int and rejected_batch_count >= total_batches_int:
        headline = (
            f"All {rejected_batch_count} extraction batches were rejected by the "
            "Bedrock guardrail."
        )
    else:
        headline = (
            f"No topic assignments were produced. {rejected_batch_count} batch(es) "
            "were rejected by the Bedrock guardrail."
        )
    detail = (
        "No responses were assigned to topics. Download the Excel output and open the "
        f"**{GUARDRAIL_INTERVENTIONS_SHEET_NAME}** sheet for batch numbers, row ranges, "
        "intervention categories (when tracing is enabled), and notes."
    )
    markdown = f"### Guardrail rejection\n\n{headline}\n\n{detail}"
    plain = f"{headline} {detail}"
    return markdown, plain


def _finalize_guardrail_rejected_batch(
    *,
    formatted_system_prompt: str,
    formatted_prompt: str,
    batch_file_path_details: str,
    model_choice_clean: str,
    response_text: str,
    whole_conversation: list,
    all_metadata_content: list,
    log_files_output_paths: list,
    existing_reference_df: pd.DataFrame,
    existing_topic_summary_df: pd.DataFrame,
    output_folder: str,
    output_debug_files: str,
    task_type: str,
    reported_batch_no: int,
    start_row: int,
    end_row: int,
    intervention_categories: str = "",
) -> Tuple:
    """Record guardrail rejection and return empty batch assignments (run continues)."""
    append_guardrail_batch_status(
        output_folder,
        batch_number=reported_batch_no,
        start_row=start_row,
        end_row=end_row,
        task_type=task_type,
        intervention_categories=intervention_categories,
    )
    print(
        f"Batch {reported_batch_no} ({task_type}): guardrail rejected — "
        "no topic assignments for this batch."
    )

    model_choice_clean_short = clean_column_name(
        model_choice_clean, max_length=20, front_characters=False
    )
    topic_table_out_path = (
        output_folder
        + batch_file_path_details
        + "_topic_table_"
        + model_choice_clean_short
        + ".csv"
    )
    reference_table_out_path = (
        output_folder
        + batch_file_path_details
        + "_reference_table_"
        + model_choice_clean_short
        + ".csv"
    )
    topic_summary_df_out_path = (
        output_folder
        + batch_file_path_details
        + "_unique_topics_"
        + model_choice_clean_short
        + ".csv"
    )

    new_topic_df = pd.DataFrame(
        columns=["General topic", "Subtopic", "Sentiment", "Response ID", "Summary"]
    )
    # Keep prior assignments; this batch adds no reference rows (responses stay unassigned).
    new_reference_df = (
        existing_reference_df.copy()
        if isinstance(existing_reference_df, pd.DataFrame)
        and not existing_reference_df.empty
        else pd.DataFrame(
            columns=[
                "Response ID",
                "General topic",
                "Subtopic",
                "Sentiment",
                "Summary",
                "Start row of group",
            ]
        )
    )
    new_topic_summary_df = (
        existing_topic_summary_df.copy()
        if isinstance(existing_topic_summary_df, pd.DataFrame)
        else pd.DataFrame()
    )

    full_prompt = formatted_system_prompt + "\n" + formatted_prompt
    (
        current_prompt_content_logged,
        current_summary_content_logged,
        current_conversation_content_logged,
        current_metadata_content_logged,
    ) = process_debug_output_iteration(
        output_debug_files,
        output_folder,
        batch_file_path_details,
        model_choice_clean,
        full_prompt,
        response_text,
        whole_conversation,
        all_metadata_content,
        log_files_output_paths,
        task_type=task_type,
    )

    return (
        new_topic_df,
        new_reference_df,
        new_topic_summary_df,
        False,
        current_prompt_content_logged,
        current_summary_content_logged,
        current_conversation_content_logged,
        current_metadata_content_logged,
        topic_table_out_path,
        reference_table_out_path,
        topic_summary_df_out_path,
    )


def process_batch_with_llm(
    is_first_batch: bool,
    formatted_system_prompt: str,
    formatted_prompt: str,
    batch_file_path_details: str,
    model_source: str,
    model_choice: str,
    in_api_key: str,
    temperature: float,
    max_tokens: int,
    azure_api_key_textbox: str,
    azure_endpoint_textbox: str,
    reasoning_suffix: str,
    local_model: object,
    tokenizer: object,
    bedrock_runtime: object,
    reported_batch_no: int,
    response_text: str,
    whole_conversation: list,
    all_metadata_content: list,
    start_row: int,
    end_row: int,
    model_choice_clean: str,
    log_files_output_paths: list,
    existing_reference_df: pd.DataFrame,
    existing_topic_summary_df: pd.DataFrame,
    batch_size: int,
    batch_basic_response_df: pd.DataFrame,
    group_name: str,
    produce_structured_summary_radio: str,
    output_folder: str,
    output_debug_files: str,
    task_type: str,
    assistant_prefill: str = "",
    api_url: str = None,
    sentiment_checkbox: str = "Negative, Neutral, or Positive",
    force_zero_shot_radio: str = "No",
    include_topic_confidence_radio: str = "Yes" if INCLUDE_TOPIC_CONFIDENCE else "No",
):
    """Helper function to process a batch with LLM, handling the common logic between first and subsequent batches.

    This function orchestrates the interaction with various LLM providers (Gemini, Azure/OpenAI, AWS Bedrock, Local)
    to process a given batch of data. It constructs the client, calls the LLM with the specified prompts,
    and then processes the LLM's response to extract topics, references, and summaries, writing them to output files.
    It also handles error conditions related to LLM output parsing.

    Args:
        is_first_batch (bool): True if this is the first batch being processed, False otherwise.
        formatted_system_prompt (str): The system prompt to be sent to the LLM.
        formatted_prompt (str): The main user prompt for the LLM.
        batch_file_path_details (str): String containing details for constructing batch-specific file paths.
        model_source (str): The source of the LLM (e.g., "Gemini", "Azure/OpenAI", "AWS Bedrock", "Local").
        model_choice (str): The specific model chosen (e.g., "gemini-pro", "gpt-4", "anthropic.claude-v2").
        in_api_key (str): API key for the chosen model source (if applicable).
        temperature (float): The sampling temperature for the LLM, controlling randomness.
        max_tokens (int): The maximum number of tokens to generate in the LLM's response.
        azure_api_key_textbox (str): API key for Azure OpenAI (if `model_source` is Azure/OpenAI).
        azure_endpoint_textbox (str): Endpoint URL for Azure OpenAI (if `model_source` is Azure/OpenAI).
        reasoning_suffix (str): Additional text to append to the system prompt for reasoning (primarily for local models).
        local_model (object): The loaded local model object (if `model_source` is Local).
        tokenizer (object): The tokenizer object for local models.
        bedrock_runtime (object): AWS Bedrock runtime client object (if `model_source` is AWS Bedrock).
        reported_batch_no (int): The current batch number being processed and reported.
        response_text (str): The raw text response from the LLM (can be pre-filled or from a previous step).
        whole_conversation (list): A list representing the entire conversation history.
        all_metadata_content (list): Metadata associated with each turn in the conversation.
        start_row (int): The starting row index of the current batch in the original dataset.
        end_row (int): The ending row index of the current batch in the original dataset.
        model_choice_clean (str): A cleaned, short name for the chosen model.
        log_files_output_paths (list): A list of paths to log files generated during processing.
        existing_reference_df (pd.DataFrame): DataFrame containing existing reference data.
        existing_topic_summary_df (pd.DataFrame): DataFrame containing existing topic summary data.
        batch_size (int): The number of items processed in each batch.
        batch_basic_response_df (pd.DataFrame): DataFrame containing basic responses for the current batch.
        group_name (str): The name of the group associated with the current batch.
        produce_structured_summary_radio (str): Indicates whether to produce structured summaries ("Yes" or "No").
        output_folder (str): The directory where all output files will be saved.
        output_debug_files (str): Flag indicating whether to output debug files ("Yes" or "No").
        task_type (str): The type of task being performed (e.g., "topic_extraction", "summarisation").
        assistant_prefill (str, optional): Optional prefill text for the assistant's response. Defaults to "".

    Returns:
        tuple: A tuple containing various output paths and DataFrames after processing the batch:
            - topic_table_out_path (str): Path to the output CSV for the topic table.
            - reference_table_out_path (str): Path to the output CSV for the reference table.
            - topic_summary_df_out_path (str): Path to the output CSV for the topic summary DataFrame.
            - new_topic_df (pd.DataFrame): DataFrame of newly extracted topics.
            - new_reference_df (pd.DataFrame): DataFrame of newly extracted references.
            - new_topic_summary_df (pd.DataFrame): DataFrame of the updated topic summary.
            - batch_file_path_details (str): The batch file path details used.
            - is_error (bool): True if an error occurred during processing, False otherwise.
    """
    client = list()
    client_config = dict()

    # Prepare clients before query
    if "Gemini" in model_source:
        # print("Using Gemini model:", model_choice)
        client, client_config = construct_gemini_generative_model(
            in_api_key=in_api_key,
            temperature=temperature,
            model_choice=model_choice,
            system_prompt=formatted_system_prompt,
            max_tokens=max_tokens,
        )
    elif "Azure/OpenAI" in model_source:
        # print("Using Azure/OpenAI AI Inference model:", model_choice)
        if azure_api_key_textbox:
            os.environ["AZURE_INFERENCE_CREDENTIAL"] = azure_api_key_textbox
        client, client_config = construct_azure_client(
            in_api_key=azure_api_key_textbox, endpoint=azure_endpoint_textbox
        )
    elif "AWS" in model_source:
        # print("Using AWS Bedrock model:", model_choice)
        pass
    elif "Local" in model_source:
        # print("Using local model:", model_choice)
        pass
    elif "inference-server" in model_source:
        # print("Using inference-server model:", model_choice)
        pass
    else:
        raise ValueError(f"Unsupported model source: {model_source}")

    batch_prompts = [formatted_prompt]

    # Apply reasoning suffix for GPT-OSS models (Local, inference-server, or AWS)
    is_gpt_oss_model = (
        "gpt-oss" in model_choice.lower() or "gpt_oss" in model_choice.lower()
    )

    if is_gpt_oss_model:
        # Use default reasoning suffix if not set
        effective_reasoning_suffix = (
            reasoning_suffix if reasoning_suffix else "Reasoning: low"
        )
        if effective_reasoning_suffix:
            formatted_system_prompt = (
                formatted_system_prompt + "\n" + effective_reasoning_suffix
            )
    elif "Local" in model_source and reasoning_suffix:
        # For other local models, use reasoning_suffix if provided
        formatted_system_prompt = formatted_system_prompt + "\n" + reasoning_suffix

    # Combine system prompt and user prompt for token counting
    full_input_text = formatted_system_prompt + "\n" + formatted_prompt

    # Count tokens in the input text
    from tools.dedup_summaries import (
        _inference_server_prompt_token_count,
        count_tokens_in_text,
    )

    if "inference-server" in str(model_source).lower() and api_url:
        messages = [
            {"role": "system", "content": formatted_system_prompt},
            {"role": "user", "content": formatted_prompt},
        ]
        input_token_count = _inference_server_prompt_token_count(api_url, messages)
        if input_token_count is None:
            input_token_count = count_tokens_in_text(
                full_input_text, tokenizer, model_source
            )
            print(
                "Warning: Using approximate token count for inference-server; "
                "server-side tokenization endpoint not available."
            )
    else:
        input_token_count = count_tokens_in_text(
            full_input_text, tokenizer, model_source
        )

    # Apply context headroom to reduce risk of server-side tokenization mismatch
    try:
        _headroom = float(LLM_CONTEXT_HEADROOM_FRACTION)
    except Exception:
        _headroom = 0.05
    _headroom = min(max(_headroom, 0.0), 0.5)
    effective_limit = max(1, int(LLM_CONTEXT_LENGTH * (1.0 - _headroom)))

    # Check if input exceeds context length (with headroom)
    if input_token_count > effective_limit:
        error_message = (
            f"Input text exceeds LLM context length (with headroom). "
            f"Input tokens: {input_token_count}, Max (effective): {effective_limit} "
            f"(raw max: {LLM_CONTEXT_LENGTH}). Please reduce the input text size."
        )
        print(error_message)
        raise ValueError(error_message)

    print(f"Input token count: {input_token_count} (Max effective: {effective_limit})")

    conversation_history = list()
    whole_conversation = list()

    # Process requests to large language model with retry logic for incomplete outputs
    max_retries = 3
    retry_count = 0
    retry_needed = True
    original_temperature = temperature
    current_temperature = temperature
    guardrail_intervened = False
    is_error = False
    has_incomplete_output = False

    while retry_needed and retry_count < max_retries:
        # Adjust temperature on each retry (not on first attempt). Bedrock rejects values above 1.0.
        if retry_count > 0:
            current_temperature = adjust_retry_temperature(
                original_temperature, retry_count
            )
            print(
                f"Adjusting temperature to {current_temperature:.1f} for retry attempt {retry_count + 1}"
            )

            # Recreate client with updated temperature if using Gemini
            if "Gemini" in model_source:
                client, client_config = construct_gemini_generative_model(
                    in_api_key=in_api_key,
                    temperature=current_temperature,
                    model_choice=model_choice,
                    system_prompt=formatted_system_prompt,
                    max_tokens=max_tokens,
                )

        (
            responses,
            conversation_history,
            whole_conversation,
            all_metadata_content,
            response_text,
            guardrail_intervened,
        ) = call_llm_with_markdown_table_checks(
            batch_prompts,
            formatted_system_prompt,
            conversation_history,
            whole_conversation,
            all_metadata_content,
            client,
            client_config,
            model_choice,
            current_temperature,
            reported_batch_no,
            local_model,
            tokenizer,
            bedrock_runtime,
            model_source,
            MAX_OUTPUT_VALIDATION_ATTEMPTS,
            assistant_prefill=assistant_prefill,
            master=not is_first_batch,
            api_url=api_url,
        )

        if guardrail_intervened:
            return _finalize_guardrail_rejected_batch(
                formatted_system_prompt=formatted_system_prompt,
                formatted_prompt=formatted_prompt,
                batch_file_path_details=batch_file_path_details,
                model_choice_clean=model_choice_clean,
                response_text=response_text,
                whole_conversation=whole_conversation,
                all_metadata_content=all_metadata_content,
                log_files_output_paths=log_files_output_paths,
                existing_reference_df=existing_reference_df,
                existing_topic_summary_df=existing_topic_summary_df,
                output_folder=output_folder,
                output_debug_files=output_debug_files,
                task_type=task_type,
                reported_batch_no=reported_batch_no,
                start_row=start_row,
                end_row=end_row,
                intervention_categories=guardrail_categories_from_responses(responses),
            )

        # print("Response text:", response_text)

        # Return output tables
        (
            topic_table_out_path,
            reference_table_out_path,
            topic_summary_df_out_path,
            new_topic_df,
            new_reference_df,
            new_topic_summary_df,
            batch_file_path_details,
            is_error,
            has_incomplete_output,
        ) = write_llm_output_and_logs(
            response_text,
            whole_conversation,
            all_metadata_content,
            batch_file_path_details,
            start_row,
            end_row,
            model_choice_clean,
            log_files_output_paths,
            existing_reference_df,
            existing_topic_summary_df,
            batch_size,
            batch_basic_response_df,
            group_name,
            produce_structured_summary_radio,
            output_folder=output_folder,
            sentiment_checkbox=sentiment_checkbox,
            force_zero_shot_radio=force_zero_shot_radio,
            include_topic_confidence_radio=include_topic_confidence_radio,
        )

        # Check if output has unexpected column count (incomplete / malformed format)
        # This indicates the LLM didn't follow the format properly
        if has_incomplete_output:
            retry_count += 1
            if retry_count < max_retries:
                next_temperature = adjust_retry_temperature(
                    original_temperature, retry_count
                )
                print(
                    f"LLM output table has unexpected column count (incomplete/malformed format). "
                    f"Retrying LLM call with temperature {next_temperature:.1f} "
                    f"(attempt {retry_count + 1}/{max_retries})..."
                )
                retry_needed = True
                continue
            else:
                print(
                    f"LLM output still incomplete after {max_retries} attempts. Proceeding with repaired data."
                )
                retry_needed = False
        else:
            retry_needed = False

    # If error in table parsing, leave function
    if is_error is True:
        if is_first_batch:
            raise Exception("Error in output table parsing")
        else:
            final_message_out = "Could not complete summary, error in LLM output."
            raise Exception(final_message_out)

    # Write final output to text file and objects for logging purposes
    full_prompt = formatted_system_prompt + "\n" + formatted_prompt

    (
        current_prompt_content_logged,
        current_summary_content_logged,
        current_conversation_content_logged,
        current_metadata_content_logged,
    ) = process_debug_output_iteration(
        output_debug_files,
        output_folder,
        batch_file_path_details,
        model_choice_clean,
        full_prompt,
        response_text,
        whole_conversation,
        all_metadata_content,
        log_files_output_paths,
        task_type=task_type,
    )

    # print("Finished processing batch with LLM")

    return (
        new_topic_df,
        new_reference_df,
        new_topic_summary_df,
        is_error,
        current_prompt_content_logged,
        current_summary_content_logged,
        current_conversation_content_logged,
        current_metadata_content_logged,
        topic_table_out_path,
        reference_table_out_path,
        topic_summary_df_out_path,
    )


def extract_topics(
    in_data_file: gr.FileData,
    file_data: pd.DataFrame,
    existing_topics_table: pd.DataFrame,
    existing_reference_df: pd.DataFrame,
    existing_topic_summary_df: pd.DataFrame,
    unique_table_df_display_table_markdown: str,
    file_name: str,
    num_batches: int,
    in_api_key: str,
    temperature: float,
    chosen_cols: List[str],
    model_choice: str,
    candidate_topics: gr.FileData = None,
    latest_batch_completed: int = 0,
    out_message: List = list(),
    out_file_paths: List = list(),
    log_files_output_paths: List = list(),
    first_loop_state: bool = False,
    all_metadata_content_str: str = "",
    initial_table_prompt: str = initial_table_prompt,
    initial_table_system_prompt: str = initial_table_system_prompt,
    add_existing_topics_system_prompt: str = add_existing_topics_system_prompt,
    add_existing_topics_prompt: str = add_existing_topics_prompt,
    number_of_prompts_used: int = 1,
    batch_size: int = 5,
    context_textbox: str = "",
    time_taken: float = 0,
    sentiment_checkbox: str = "Negative, Neutral, or Positive",
    force_zero_shot_radio: str = "No",
    in_excel_sheets: List[str] = list(),
    force_single_topic_radio: str = "No",
    include_topic_confidence_radio: str = "Yes" if INCLUDE_TOPIC_CONFIDENCE else "No",
    output_folder: str = OUTPUT_FOLDER,
    force_single_topic_prompt: str = force_single_topic_prompt,
    group_name: str = "All",
    produce_structured_summary_radio: str = "No",
    aws_access_key_textbox: str = "",
    aws_secret_key_textbox: str = "",
    aws_region_textbox: str = "",
    hf_api_key_textbox: str = "",
    azure_api_key_textbox: str = "",
    azure_endpoint_textbox: str = "",
    max_tokens: int = max_tokens,
    model_name_map: dict = model_name_map,
    existing_logged_content: list = list(),
    max_time_for_loop: int = max_time_for_loop,
    CHOSEN_LOCAL_MODEL_TYPE: str = CHOSEN_LOCAL_MODEL_TYPE,
    reasoning_suffix: str = reasoning_suffix,
    output_debug_files: str = output_debug_files,
    model: object = list(),
    tokenizer: object = list(),
    assistant_model: object = list(),
    max_rows: int = max_rows,
    original_full_file_name: str = "",
    additional_instructions_summary_format: str = "",
    additional_validation_issues_provided: str = "",
    api_url: str = None,
    max_topics_number: int = MAXIMUM_ALLOWED_TOPICS,
    progress=Progress(track_tqdm=True),
):
    """
    Query an LLM (local, (Gemma/GPT-OSS if local, Gemini, AWS Bedrock or Azure/OpenAI AI Inference) with up to three prompts about a table of open text data. Up to 'batch_size' rows will be queried at a time.

    Parameters:
    - in_data_file (gr.File): Gradio file object containing input data
    - file_data (pd.DataFrame): Pandas dataframe containing the consultation response data.
    - existing_topics_table (pd.DataFrame): Pandas dataframe containing the latest master topic table that has been iterated through batches.
    - existing_reference_df (pd.DataFrame): Pandas dataframe containing the list of Response reference numbers alongside the derived topics and subtopics.
    - existing_topic_summary_df (pd.DataFrame): Pandas dataframe containing the unique list of topics, subtopics, sentiment and summaries until this point.
    - unique_table_df_display_table_markdown (str): Table for display in markdown format.
    - file_name (str): File name of the data file.
    - num_batches (int): Number of batches required to go through all the response rows.
    - in_api_key (str): The API key for authentication (Google Gemini).
    - temperature (float): The temperature parameter for the model.
    - chosen_cols (List[str]): A list of chosen columns to process.
    - candidate_topics (gr.FileData): File with a table of existing candidate topics files submitted by the user.
    - model_choice (str): The choice of model to use.
    - latest_batch_completed (int): The index of the latest file completed.
    - out_message (list): A list to store output messages.
    - out_file_paths (list): A list to store output file paths.
    - log_files_output_paths (list): A list to store log file output paths.
    - first_loop_state (bool): A flag indicating the first loop state.
    - all_metadata_content_str (str): A string to store whole conversation metadata.
    - initial_table_prompt (str): The first prompt for the model.
    - initial_table_system_prompt (str): The system prompt for the model.
    - add_existing_topics_system_prompt (str): The system prompt for the summary part of the model.
    - add_existing_topics_prompt (str): The prompt for the model summary.
    - number of requests (int): The number of prompts to send to the model.
    - batch_size (int): The number of data rows to consider in each request.
    - context_textbox (str, optional): A string giving some context to the consultation/task.
    - time_taken (float, optional): The amount of time taken to process the responses up until this point.
    - sentiment_checkbox (str, optional): What type of sentiment analysis should the topic modeller do?
    - force_zero_shot_radio (str, optional): Should responses be forced into submitted candidate topics. Only has an effect when an initial candidate topics file/list is submitted.
    - in_excel_sheets (List[str], optional): List of excel sheets to load from input file.
    - force_single_topic_radio (str, optional): Should the model be forced to assign only one single topic to each response (effectively a classifier).
    - produce_structured_summary_radio (str, optional): Should the model create a structured summary instead of extracting topics.
    - output_folder (str, optional): Output folder where results will be stored.
    - force_single_topic_prompt (str, optional): The prompt for forcing the model to assign only one single topic to each response.
    - aws_access_key_textbox (str, optional): AWS access key for account with Bedrock permissions.
    - aws_secret_key_textbox (str, optional): AWS secret key for account with Bedrock permissions.
    - hf_api_key_textbox (str, optional): Hugging Face API key for account with Hugging Face permissions.
    - max_tokens (int): The maximum number of tokens for the model.
    - model_name_map (dict, optional): A dictionary mapping full model name to shortened.
    - existing_logged_content (list, optional): A list of existing logged content.
    - max_time_for_loop (int, optional): The number of seconds maximum that the function should run for before breaking (to run again, this is to avoid timeouts with some AWS services if deployed there).
    - CHOSEN_LOCAL_MODEL_TYPE (str, optional): The name of the chosen local model.
    - reasoning_suffix (str, optional): The suffix for the reasoning system prompt.
    - output_debug_files (str, optional): Flag indicating whether to output debug files ("True" or "False").
    - model: Model object for local inference.
    - tokenizer: Tokenizer object for local inference.
    - assistant_model: Assistant model object for local inference.
    - max_rows: The maximum number of rows to process.
    - original_full_file_name: The original full file name.
    - additional_instructions_summary_format: Initial instructions to guide the format for the initial summary of the topics.
    - additional_validation_issues_provided: Additional validation issues provided by the user.
    - progress (Progress): A progress tracker.

    """

    # Ensure custom model_choice is registered in model_name_map
    ensure_model_in_map(model_choice, model_name_map)

    force_zero_shot_radio = effective_force_zero_shot_radio(
        force_zero_shot_radio, candidate_topics
    )

    tic = time.perf_counter()

    final_time = 0.0
    all_metadata_content = list()
    create_revised_general_topics = False
    local_model = None
    tokenizer = None
    zero_shot_topics_df = pd.DataFrame()
    missing_df = pd.DataFrame()
    new_reference_df = pd.DataFrame(
        columns=[
            "Response ID",
            "General topic",
            "Subtopic",
            "Sentiment",
            "Start row of group",
            "Group",
            "Topic number",
            "Summary",
        ]
    )
    new_topic_summary_df = pd.DataFrame(
        columns=[
            "General topic",
            "Subtopic",
            "Sentiment",
            "Group",
            "Number of responses",
            "Summary",
        ]
    )
    if existing_topic_summary_df.empty:
        existing_topic_summary_df = pd.DataFrame(
            columns=[
                "General topic",
                "Subtopic",
                "Sentiment",
                "Group",
                "Number of responses",
                "Summary",
            ]
        )
    if existing_reference_df.empty:
        existing_reference_df = pd.DataFrame(
            columns=[
                "Response ID",
                "General topic",
                "Subtopic",
                "Sentiment",
                "Start row of group",
                "Group",
                "Topic number",
                "Summary",
            ]
        )

    # Clean topic names in initial dataframes to ensure consistent formatting throughout processing
    if not existing_reference_df.empty:
        for col_name in ["General topic", "Subtopic"]:
            if (
                col_name in existing_reference_df.columns
                and not existing_reference_df[col_name].isnull().all()
            ):
                existing_reference_df[col_name] = existing_reference_df[col_name].apply(
                    normalize_topic_name_for_llm
                )
    if not existing_topic_summary_df.empty:
        for col_name in ["General topic", "Subtopic"]:
            if (
                col_name in existing_topic_summary_df.columns
                and not existing_topic_summary_df[col_name].isnull().all()
            ):
                existing_topic_summary_df[col_name] = existing_topic_summary_df[
                    col_name
                ].apply(normalize_topic_name_for_llm)
    if not existing_topics_table.empty:
        for col_name in ["General topic", "Subtopic"]:
            if (
                col_name in existing_topics_table.columns
                and not existing_topics_table[col_name].isnull().all()
            ):
                existing_topics_table[col_name] = existing_topics_table[col_name].apply(
                    normalize_topic_name_for_llm
                )

    new_topic_df = pd.DataFrame(
        columns=[
            "General topic",
            "Subtopic",
            "Sentiment",
            "Group",
            "Number of responses",
            "Summary",
        ]
    )
    pd.DataFrame(
        columns=[
            "Response ID",
            "General topic",
            "Subtopic",
            "Sentiment",
            "Start row of group",
            "Group",
            "Topic number",
            "Summary",
        ]
    )
    pd.DataFrame(
        columns=[
            "General topic",
            "Subtopic",
            "Sentiment",
            "Group",
            "Number of responses",
            "Summary",
        ]
    )
    task_type = "Topic extraction"

    # Logged content
    all_prompts_content = list()
    all_responses_content = list()
    all_conversation_content = list()
    all_metadata_content = list()
    all_groups_content = list()
    all_batches_content = list()
    all_model_choice_content = list()
    all_validated_content = list()
    all_task_type_content = list()
    all_file_names_content = list()
    all_groups_logged_content = list()
    # Need to reduce output file names as full length files may be too long
    model_choice_clean = model_name_map[model_choice]["short_name"]
    model_choice_clean_short = clean_column_name(
        model_choice_clean, max_length=20, front_characters=False
    )
    in_column_cleaned = clean_column_name(chosen_cols, max_length=20)
    file_name_clean = clean_column_name(
        file_name, max_length=20, front_characters=False
    )

    # If you have a file input but no file data it hasn't yet been loaded. Load it here.
    if file_data.empty:
        print("No data table found, loading from file")
        try:
            (
                in_colnames_drop,
                in_excel_sheets,
                file_name,
                join_colnames,
                join_colnames_drop,
            ) = put_columns_in_df(in_data_file)
            file_data, file_name, num_batches = load_in_data_file(
                in_data_file, chosen_cols, batch_size_default, in_excel_sheets
            )
        except Exception as e:
            out_message = "Could not load in data file due to: " + str(e)
            print(out_message)
            raise Exception(out_message)

    if file_data.shape[0] > max_rows:
        out_message = (
            "Your data has more than "
            + str(max_rows)
            + " rows, which has been set as the maximum in the application configuration."
        )
        print(out_message)
        raise Exception(out_message)

    model_choice_clean = model_name_map[model_choice]["short_name"]
    model_source = model_name_map[model_choice]["source"]

    bedrock_runtime = connect_to_bedrock_runtime(
        model_name_map,
        model_choice,
        aws_access_key_textbox,
        aws_secret_key_textbox,
        aws_region_textbox,
    )

    # If this is the first time around, set variables to 0/blank
    if first_loop_state is True:
        if (latest_batch_completed == 999) | (latest_batch_completed == 0):
            latest_batch_completed = 0
            out_message = list()
            out_file_paths = list()
            final_time = 0

            if (model_source == "Local") & (RUN_LOCAL_MODEL == "1") & (not model):
                progress(0.1, f"Using local model: {model_choice_clean}")
                local_model = get_model()
                tokenizer = get_tokenizer()
                get_assistant_model()

    if num_batches > 0:
        progress_measure = round(latest_batch_completed / num_batches, 1)
        progress(progress_measure, desc="Querying large language model")
    else:
        progress(0.1, desc="Querying large language model")

    latest_batch_completed = int(latest_batch_completed)
    num_batches = int(num_batches)

    if latest_batch_completed == 0:
        from tools.bedrock_guardrail_batch_status import clear_guardrail_batch_status

        clear_guardrail_batch_status(output_folder)

    if latest_batch_completed < num_batches:

        # Load file
        # If out message or out_file_paths are blank, change to a list so it can be appended to
        if isinstance(out_message, str):
            out_message = [out_message]

        if not out_file_paths:
            out_file_paths = list()

        if "anthropic.claude-3-sonnet" in model_choice and file_data.shape[1] > 300:
            out_message = "Your data has more than 300 rows, using the Sonnet model will be too expensive. Please choose the Haiku model instead."
            print(out_message)
            raise Exception(out_message)

        sentiment_prefix = "In the next column named 'Sentiment', "
        sentiment_suffix = "."
        if sentiment_checkbox == "Negative, Neutral, or Positive":
            sentiment_prompt = (
                sentiment_prefix
                + negative_neutral_positive_sentiment_prompt
                + sentiment_suffix
            )
        elif sentiment_checkbox == "Negative or Positive":
            sentiment_prompt = (
                sentiment_prefix
                + negative_or_positive_sentiment_prompt
                + sentiment_suffix
            )
        elif sentiment_checkbox == "Do not assess sentiment":
            sentiment_prompt = ""  # Just remove line completely. Previous: sentiment_prefix + do_not_assess_sentiment_prompt + sentiment_suffix
        else:
            sentiment_prompt = (
                sentiment_prefix + default_sentiment_prompt + sentiment_suffix
            )

        if context_textbox and "The context of this analysis is" not in context_textbox:
            context_textbox = (
                "The context of this analysis is '" + context_textbox + "'."
            )

        topics_loop_description = (
            "Extracting topics from response batches (each batch of "
            + str(batch_size)
            + " responses)."
        )
        total_batches_to_do = num_batches - latest_batch_completed
        topics_loop = progress.tqdm(
            range(total_batches_to_do),
            desc=topics_loop_description,
            unit="batches remaining",
        )

        for i in topics_loop:
            reported_batch_no = latest_batch_completed + 1
            print(f"Running response batch: {reported_batch_no}/{num_batches}")

            # Call the function to prepare the input table
            (
                simplified_csv_table_path,
                normalised_simple_markdown_table,
                start_row,
                end_row,
                batch_basic_response_df,
            ) = data_file_to_markdown_table(
                file_data, file_name, chosen_cols, latest_batch_completed, batch_size
            )

            if batch_basic_response_df.shape[0] == 1:
                response_reference_format = ""  # Blank, as the topics will always refer to the single response provided, '1'
            else:
                response_reference_format = "\n" + default_response_reference_format

            # If the response table is not empty, add it to the prompt with an intro line
            if normalised_simple_markdown_table:
                response_table_prompt = (
                    "Response table:\n" + normalised_simple_markdown_table
                )
            else:
                response_table_prompt = ""

            existing_topic_summary_df.rename(
                columns={"Main heading": "General topic", "Subheading": "Subtopic"},
                inplace=True,
                errors="ignore",
            )
            existing_reference_df.rename(
                columns={"Main heading": "General topic", "Subheading": "Subtopic"},
                inplace=True,
                errors="ignore",
            )

            # If the latest batch of responses contains at least one instance of text
            if not batch_basic_response_df.empty:

                # If this is the second batch, the master table will refer back to the current master table when assigning topics to the new table. Also runs if there is an existing list of topics supplied by the user
                if latest_batch_completed >= 1 or has_submitted_candidate_topics(
                    candidate_topics
                ):

                    formatted_system_prompt = add_existing_topics_system_prompt.format(
                        consultation_context=context_textbox,
                        column_name=resolve_column_name(chosen_cols),
                    )

                    # Preparing candidate topics if no topics currently exist
                    if (
                        has_submitted_candidate_topics(candidate_topics)
                        and existing_topic_summary_df.empty
                    ):

                        # 'Zero shot topics' are those supplied by the user
                        # Handle both string paths (CLI) and gr.FileData objects (Gradio)
                        # Supports CSV, Excel (.xlsx), and Parquet files
                        candidate_topics_path = (
                            candidate_topics
                            if isinstance(candidate_topics, str)
                            else getattr(candidate_topics, "name", None)
                        )
                        if candidate_topics_path is None:
                            raise ValueError(
                                "candidate_topics must be a file path string or a FileData object with a 'name' attribute"
                            )

                        # Read the file (supports CSV, Excel .xlsx, and Parquet)
                        # For Excel files, reads the first sheet by default
                        try:
                            zero_shot_topics = read_file(candidate_topics_path)
                        except Exception as e:
                            raise ValueError(
                                f"Error reading candidate topics file '{candidate_topics_path}': {str(e)}. "
                                f"Supported formats: CSV (.csv), Excel (.xlsx), and Parquet (.parquet). "
                                f"For Excel files, the first sheet will be used."
                            ) from e

                        zero_shot_topics = zero_shot_topics.fillna(
                            ""
                        )  # Replace NaN with empty string
                        zero_shot_topics = zero_shot_topics.astype(str)

                        zero_shot_topics_df = generate_zero_shot_topics_df(
                            zero_shot_topics,
                            force_zero_shot_radio,
                            create_revised_general_topics,
                            max_topic_no=max_topics_number,
                        )

                        # This part concatenates all zero shot and new topics together, so that for the next prompt the LLM will have the full list available
                        if (
                            not existing_topic_summary_df.empty
                            and force_zero_shot_radio != "Yes"
                        ):
                            existing_topic_summary_df = pd.concat(
                                [existing_topic_summary_df, zero_shot_topics_df]
                            ).drop_duplicates("Subtopic")
                        else:
                            existing_topic_summary_df = zero_shot_topics_df

                    if (
                        has_submitted_candidate_topics(candidate_topics)
                        and not zero_shot_topics_df.empty
                    ):
                        # If you have already created revised zero shot topics, concat to the current
                        existing_topic_summary_df = pd.concat(
                            [existing_topic_summary_df, zero_shot_topics_df]
                        )

                    existing_topic_summary_df["Number of responses"] = ""
                    # existing_topic_summary_df.fillna("", inplace=True)
                    existing_topic_summary_df["General topic"] = (
                        existing_topic_summary_df["General topic"].str.replace(
                            "(?i)^Nan$", "", regex=True
                        )
                    )
                    existing_topic_summary_df["Subtopic"] = existing_topic_summary_df[
                        "Subtopic"
                    ].str.replace("(?i)^Nan$", "", regex=True)
                    existing_topic_summary_df = (
                        existing_topic_summary_df.drop_duplicates()
                    )

                    # If user has chosen to try to force zero shot topics, then the prompt is changed to ask the model not to deviate at all from submitted topic list.
                    keep_cols = [
                        col
                        for col in ["General topic", "Subtopic", "Description"]
                        if col in existing_topic_summary_df.columns
                        and not existing_topic_summary_df[col]
                        .replace(r"^\s*$", pd.NA, regex=True)
                        .isna()
                        .all()
                    ]

                    # Create topics table to be presented to LLM
                    topics_df_for_markdown = existing_topic_summary_df[
                        keep_cols
                    ].drop_duplicates(keep_cols)
                    if (
                        "General topic" in topics_df_for_markdown.columns
                        and "Subtopic" in topics_df_for_markdown.columns
                    ):
                        topics_df_for_markdown = topics_df_for_markdown.sort_values(
                            ["General topic", "Subtopic"]
                        )

                    if "Description" in existing_topic_summary_df:
                        if existing_topic_summary_df["Description"].isnull().all():
                            existing_topic_summary_df.drop(
                                "Description", axis=1, inplace=True
                            )

                    if not _use_topic_extraction_prompts(
                        produce_structured_summary_radio
                    ):
                        if "General topic" in topics_df_for_markdown.columns:
                            topics_df_for_markdown.rename(
                                columns={"General topic": "Main heading"},
                                inplace=True,
                                errors="ignore",
                            )
                        if "Subtopic" in topics_df_for_markdown.columns:
                            topics_df_for_markdown.rename(
                                columns={"Subtopic": "Subheading"},
                                inplace=True,
                                errors="ignore",
                            )

                    # Remove duplicate General topic and subtopic names, prioritising topics where a general topic is provided
                    if (
                        "General topic" in topics_df_for_markdown.columns
                        and "Subtopic" in topics_df_for_markdown.columns
                    ):
                        topics_df_for_markdown = topics_df_for_markdown.sort_values(
                            ["General topic", "Subtopic"], ascending=[False, True]
                        )
                        topics_df_for_markdown = topics_df_for_markdown.drop_duplicates(
                            ["General topic", "Subtopic"], keep="first"
                        )
                        topics_df_for_markdown = topics_df_for_markdown.sort_values(
                            ["General topic", "Subtopic"], ascending=[True, True]
                        )
                    elif "Subtopic" in topics_df_for_markdown.columns:
                        topics_df_for_markdown = topics_df_for_markdown.sort_values(
                            ["Subtopic"], ascending=[True]
                        )
                        topics_df_for_markdown = topics_df_for_markdown.drop_duplicates(
                            ["Subtopic"], keep="first"
                        )
                        topics_df_for_markdown = topics_df_for_markdown.sort_values(
                            ["Subtopic"], ascending=[True]
                        )
                    elif (
                        "Main heading" in topics_df_for_markdown.columns
                        and "Subheading" in topics_df_for_markdown.columns
                    ):
                        topics_df_for_markdown = topics_df_for_markdown.sort_values(
                            ["Main heading", "Subheading"], ascending=[True, True]
                        )
                        topics_df_for_markdown = topics_df_for_markdown.drop_duplicates(
                            ["Main heading", "Subheading"], keep="first"
                        )
                        topics_df_for_markdown = topics_df_for_markdown.sort_values(
                            ["Main heading", "Subheading"], ascending=[True, True]
                        )

                    if app_config.SHUFFLE_CANDIDATE_TOPICS_IN_BATCH_PROMPTS:
                        topics_df_for_markdown = order_topics_for_batch_prompt(
                            topics_df_for_markdown,
                            shuffle=True,
                            random_seed=random_seed + reported_batch_no,
                        )
                        if not topics_df_for_markdown.empty:
                            print(
                                f"Shuffling {len(topics_df_for_markdown)} suggested topics "
                                f"for batch {reported_batch_no} prompt"
                            )

                    # print("Number of topics:", topics_df_for_markdown.shape[0])

                    # Clean topic names before converting to markdown to ensure consistent formatting
                    if "General topic" in topics_df_for_markdown.columns:
                        topics_df_for_markdown["General topic"] = (
                            topics_df_for_markdown["General topic"].apply(
                                normalize_topic_name_for_llm
                            )
                        )
                    if "Subtopic" in topics_df_for_markdown.columns:
                        topics_df_for_markdown["Subtopic"] = topics_df_for_markdown[
                            "Subtopic"
                        ].apply(normalize_topic_name_for_llm)
                    if "Main heading" in topics_df_for_markdown.columns:
                        topics_df_for_markdown["Main heading"] = topics_df_for_markdown[
                            "Main heading"
                        ].apply(normalize_topic_name_for_llm)
                    if "Subheading" in topics_df_for_markdown.columns:
                        topics_df_for_markdown["Subheading"] = topics_df_for_markdown[
                            "Subheading"
                        ].apply(normalize_topic_name_for_llm)

                    unique_topics_markdown = topics_df_for_markdown.to_markdown(
                        index=False
                    )
                    unique_topics_markdown = normalise_string(unique_topics_markdown)

                    if force_zero_shot_radio == "Yes":
                        topic_assignment_prompt = force_existing_topics_prompt
                    else:
                        topic_assignment_prompt = allow_new_topics_prompt

                    # Should the outputs force only one single topic assignment per response?
                    if force_single_topic_radio != "Yes":
                        force_single_topic_prompt = ""
                    else:
                        topic_assignment_prompt = (
                            topic_assignment_prompt.replace(
                                "Assign topics", "Assign a topic"
                            )
                            .replace("assign Subtopics", "assign a Subtopic")
                            .replace("Subtopics", "Subtopic")
                            .replace("Topics", "Topic")
                            .replace("topics", "a topic")
                        )

                    # Format the summary prompt with the response table and topics
                    if _use_topic_extraction_prompts(produce_structured_summary_radio):
                        formatted_summary_prompt = add_existing_topics_prompt.format(
                            validate_prompt_prefix="",
                            response_table=response_table_prompt,
                            topics=unique_topics_markdown,
                            topic_assignment=topic_assignment_prompt,
                            force_single_topic=force_single_topic_prompt,
                            sentiment_choices=sentiment_prompt,
                            confidence_choices=_confidence_choices_prompt(
                                include_topic_confidence_radio
                            ),
                            response_reference_format=response_reference_format,
                            add_existing_topics_summary_format=additional_instructions_summary_format,
                            previous_table_introduction="",
                            previous_table="",
                            validate_prompt_suffix="",
                        )
                    else:
                        formatted_summary_prompt = structured_summary_prompt.format(
                            response_table=response_table_prompt,
                            topics=unique_topics_markdown,
                            summary_format=additional_instructions_summary_format,
                        )

                    batch_file_path_details = f"{file_name_clean}_batch_{latest_batch_completed + 1}_size_{batch_size}_col_{in_column_cleaned}"

                    # Use the helper function to process the batch
                    (
                        new_topic_df,
                        new_reference_df,
                        new_topic_summary_df,
                        is_error,
                        current_prompt_content_logged,
                        current_summary_content_logged,
                        current_conversation_content_logged,
                        current_metadata_content_logged,
                        topic_table_out_path,
                        reference_table_out_path,
                        topic_summary_df_out_path,
                    ) = process_batch_with_llm(
                        is_first_batch=False,
                        formatted_system_prompt=formatted_system_prompt,
                        formatted_prompt=_extraction_user_prompt(
                            formatted_summary_prompt
                        ),
                        batch_file_path_details=batch_file_path_details,
                        model_source=model_source,
                        model_choice=model_choice,
                        in_api_key=in_api_key,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        azure_api_key_textbox=azure_api_key_textbox,
                        azure_endpoint_textbox=azure_endpoint_textbox,
                        reasoning_suffix=reasoning_suffix,
                        local_model=local_model,
                        tokenizer=tokenizer,
                        bedrock_runtime=bedrock_runtime,
                        reported_batch_no=reported_batch_no,
                        response_text="",
                        whole_conversation=list(),
                        all_metadata_content=list(),
                        start_row=start_row,
                        end_row=end_row,
                        model_choice_clean=model_choice_clean,
                        log_files_output_paths=log_files_output_paths,
                        existing_reference_df=existing_reference_df,
                        existing_topic_summary_df=existing_topic_summary_df,
                        batch_size=batch_size,
                        batch_basic_response_df=batch_basic_response_df,
                        group_name=group_name,
                        produce_structured_summary_radio=produce_structured_summary_radio,
                        output_folder=output_folder,
                        output_debug_files=output_debug_files,
                        task_type=task_type,
                        assistant_prefill=add_existing_topics_assistant_prefill,
                        api_url=api_url,
                        sentiment_checkbox=sentiment_checkbox,
                        force_zero_shot_radio=force_zero_shot_radio,
                        include_topic_confidence_radio=include_topic_confidence_radio,
                    )

                    # print("Completed batch processing")

                    all_prompts_content.append(current_prompt_content_logged)
                    all_responses_content.append(current_summary_content_logged)
                    all_conversation_content.append(current_conversation_content_logged)
                    all_metadata_content.append(current_metadata_content_logged)
                    all_groups_content.append(group_name)
                    all_batches_content.append(f"{reported_batch_no}:")
                    all_model_choice_content.append(model_choice_clean_short)
                    all_validated_content.append("No")
                    all_task_type_content.append(task_type)
                    all_file_names_content.append(original_full_file_name)

                    ## Response ID table mapping response numbers to topics
                    if output_debug_files == "True":
                        new_reference_df.drop(
                            ["1", "2", "3"], axis=1, errors="ignore"
                        ).to_csv(
                            reference_table_out_path, index=None, encoding="utf-8-sig"
                        )
                        out_file_paths.append(reference_table_out_path)

                    ## Unique topic list
                    new_topic_summary_df = pd.concat(
                        [new_topic_summary_df, existing_topic_summary_df]
                    ).drop_duplicates("Subtopic")

                    new_topic_summary_df["Group"] = group_name

                    if output_debug_files == "True":
                        new_topic_summary_df.drop(
                            ["1", "2", "3"], axis=1, errors="ignore"
                        ).to_csv(
                            topic_summary_df_out_path, index=None, encoding="utf-8-sig"
                        )
                        out_file_paths.append(topic_summary_df_out_path)

                    # Outputs for markdown table output
                    unique_table_df_display_table = new_topic_summary_df.apply(
                        lambda col: col.map(
                            lambda x: wrap_text(x, max_text_length=max_text_length)
                        )
                    )

                    if not _use_topic_extraction_prompts(
                        produce_structured_summary_radio
                    ):
                        unique_table_df_display_table = unique_table_df_display_table[
                            ["General topic", "Subtopic", "Summary"]
                        ]
                        unique_table_df_display_table.rename(
                            columns={
                                "General topic": "Main heading",
                                "Subtopic": "Subheading",
                            },
                            inplace=True,
                        )
                    else:
                        display_cols = ["General topic", "Subtopic"]
                        if (
                            _assess_sentiment(sentiment_checkbox)
                            and "Sentiment" in unique_table_df_display_table.columns
                        ):
                            display_cols.append("Sentiment")
                        display_cols.extend(["Number of responses", "Summary"])
                        display_cols = [
                            c
                            for c in display_cols
                            if c in unique_table_df_display_table.columns
                        ]
                        unique_table_df_display_table = unique_table_df_display_table[
                            display_cols
                        ]

                    unique_table_df_display_table_markdown = (
                        unique_table_df_display_table.to_markdown(index=False)
                    )

                    all_metadata_content_str = " ".join(all_metadata_content)

                    out_file_paths = [
                        col for col in out_file_paths if str(reported_batch_no) in col
                    ]
                    log_files_output_paths = [
                        col for col in out_file_paths if str(reported_batch_no) in col
                    ]
                # If this is the first batch, run this
                else:
                    formatted_system_prompt = initial_table_system_prompt.format(
                        consultation_context=context_textbox,
                        column_name=resolve_column_name(chosen_cols),
                    )

                    # Format the summary prompt with the response table and topics
                    if _use_topic_extraction_prompts(produce_structured_summary_radio):
                        formatted_initial_table_prompt = initial_table_prompt.format(
                            validate_prompt_prefix="",
                            response_table=response_table_prompt,
                            sentiment_choices=sentiment_prompt,
                            confidence_choices=_confidence_choices_prompt(
                                include_topic_confidence_radio
                            ),
                            response_reference_format=response_reference_format,
                            add_existing_topics_summary_format=additional_instructions_summary_format,
                            previous_table_introduction="",
                            previous_table="",
                            validate_prompt_suffix="",
                        )
                    else:
                        unique_topics_markdown = (
                            "No suggested headings for this summary"
                        )
                        formatted_initial_table_prompt = (
                            structured_summary_prompt.format(
                                response_table=response_table_prompt,
                                topics=unique_topics_markdown,
                            )
                        )

                    batch_file_path_details = f"{file_name_clean}_batch_{latest_batch_completed + 1}_size_{batch_size}_col_{in_column_cleaned}"

                    # Use the helper function to process the batch
                    (
                        new_topic_df,
                        new_reference_df,
                        new_topic_summary_df,
                        is_error,
                        current_prompt_content_logged,
                        current_summary_content_logged,
                        current_conversation_content_logged,
                        current_metadata_content_logged,
                        topic_table_out_path,
                        reference_table_out_path,
                        topic_summary_df_out_path,
                    ) = process_batch_with_llm(
                        is_first_batch=True,
                        formatted_system_prompt=formatted_system_prompt,
                        formatted_prompt=_extraction_user_prompt(
                            formatted_initial_table_prompt
                        ),
                        batch_file_path_details=batch_file_path_details,
                        model_source=model_source,
                        model_choice=model_choice,
                        in_api_key=in_api_key,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        azure_api_key_textbox=azure_api_key_textbox,
                        azure_endpoint_textbox=azure_endpoint_textbox,
                        reasoning_suffix=reasoning_suffix,
                        local_model=local_model,
                        tokenizer=tokenizer,
                        bedrock_runtime=bedrock_runtime,
                        reported_batch_no=reported_batch_no,
                        response_text="",
                        whole_conversation=list(),
                        all_metadata_content=list(),
                        start_row=start_row,
                        end_row=end_row,
                        model_choice_clean=model_choice_clean,
                        log_files_output_paths=log_files_output_paths,
                        existing_reference_df=existing_reference_df,
                        existing_topic_summary_df=existing_topic_summary_df,
                        batch_size=batch_size,
                        batch_basic_response_df=batch_basic_response_df,
                        group_name=group_name,
                        produce_structured_summary_radio=produce_structured_summary_radio,
                        output_folder=output_folder,
                        output_debug_files=output_debug_files,
                        task_type=task_type,
                        assistant_prefill=initial_table_assistant_prefill,
                        api_url=api_url,
                        sentiment_checkbox=sentiment_checkbox,
                        force_zero_shot_radio=force_zero_shot_radio,
                        include_topic_confidence_radio=include_topic_confidence_radio,
                    )

                    all_prompts_content.append(current_prompt_content_logged)
                    all_responses_content.append(current_summary_content_logged)
                    all_conversation_content.append(current_conversation_content_logged)
                    all_metadata_content.append(current_metadata_content_logged)
                    all_groups_content.append(group_name)
                    all_batches_content.append(f"{reported_batch_no}:")
                    all_model_choice_content.append(model_choice_clean_short)
                    all_validated_content.append("No")
                    all_task_type_content.append(task_type)
                    all_file_names_content.append(original_full_file_name)

                    if output_debug_files == "True":

                        # Output reference table
                        new_reference_df.drop(
                            ["1", "2", "3"], axis=1, errors="ignore"
                        ).to_csv(
                            reference_table_out_path, index=None, encoding="utf-8-sig"
                        )
                        out_file_paths.append(reference_table_out_path)

                    ## Unique topic list

                    new_topic_summary_df = pd.concat(
                        [new_topic_summary_df, existing_topic_summary_df]
                    ).drop_duplicates("Subtopic")

                    new_topic_summary_df["Group"] = group_name

                    if output_debug_files == "True":
                        new_topic_summary_df.drop(
                            ["1", "2", "3"], axis=1, errors="ignore"
                        ).to_csv(
                            topic_summary_df_out_path, index=None, encoding="utf-8-sig"
                        )
                        out_file_paths.append(topic_summary_df_out_path)

                    all_metadata_content.append(all_metadata_content_str)
                    all_metadata_content_str = ". ".join(all_metadata_content)

            else:
                print(
                    "Current batch of responses contains no text, moving onto next. Batch number:",
                    str(latest_batch_completed + 1),
                    ". Start row:",
                    start_row,
                    ". End row:",
                    end_row,
                )

            # Increase latest file completed count unless we are over the last batch number, then go back around
            num_batches = int(num_batches)
            latest_batch_completed = int(latest_batch_completed)
            if latest_batch_completed <= num_batches:
                latest_batch_completed += 1

            toc = time.perf_counter()
            final_time = toc - tic

            if final_time > max_time_for_loop:
                print("Max time reached, breaking loop.")
                topics_loop.close()
                tqdm._instances.clear()
                break

            # Overwrite 'existing' elements to add new tables
            existing_reference_df = new_reference_df.dropna(how="all")
            # Rebuild topic_summary_df from accumulated reference_df to ensure consistency
            # This properly aggregates response counts and handles all dimensions (General topic, Subtopic, Sentiment, Group)
            existing_topic_summary_df = create_topic_summary_df_from_reference_table(
                existing_reference_df, sentiment_checkbox=sentiment_checkbox
            )
            existing_topics_table = new_topic_df.dropna(how="all")

            # Clean General topic and Subtopic columns using the same process as zero-shot topics
            for col_name in ["General topic", "Subtopic"]:
                for df in [
                    existing_reference_df,
                    existing_topic_summary_df,
                    existing_topics_table,
                ]:
                    if col_name in df.columns and not df[col_name].isnull().all():
                        df[col_name] = df[col_name].apply(normalize_topic_name_for_llm)
            existing_reference_df = apply_forced_unassessed_general_topics(
                existing_reference_df, force_zero_shot_radio
            )
            existing_topic_summary_df = apply_forced_unassessed_general_topics(
                existing_topic_summary_df, force_zero_shot_radio
            )
            existing_topics_table = apply_forced_unassessed_general_topics(
                existing_topics_table, force_zero_shot_radio
            )

            # Deduplicate topics after each batch if enabled and conditions are met
            if (
                ENABLE_BATCH_DEDUPLICATION
                and produce_structured_summary_radio == "No"
                and not existing_reference_df.empty
                and not existing_topic_summary_df.empty
                and latest_batch_completed % BATCH_DEDUPLICATION_EVERY_N_BATCHES == 0
            ):
                print(f"Deduplicating topics after batch {latest_batch_completed}...")
                # Create temporary file names for deduplication
                reference_table_file_name = (
                    f"{file_name_clean}_batch_{latest_batch_completed}_reference"
                )
                unique_topics_table_file_name = (
                    f"{file_name_clean}_batch_{latest_batch_completed}_unique_topics"
                )

                extract_num_batches = num_batches
                extract_data_file_names_textbox = file_name

                try:
                    original_topic_summary_df = existing_topic_summary_df.copy()
                    topics_before = existing_topic_summary_df.drop_duplicates(
                        subset=["General topic", "Subtopic"]
                    ).shape[0]
                    # Check Group values before deduplication for better diagnostics
                    input_groups_before = (
                        existing_topic_summary_df["Group"].nunique()
                        if "Group" in existing_topic_summary_df.columns
                        else 0
                    )
                    input_ref_groups_before = (
                        existing_reference_df["Group"].nunique()
                        if "Group" in existing_reference_df.columns
                        else 0
                    )
                    # Call deduplicate_topics function
                    (
                        existing_reference_df,
                        existing_topic_summary_df,
                        _,
                        _,
                        _,
                    ) = deduplicate_topics(
                        reference_df=existing_reference_df,
                        topic_summary_df=existing_topic_summary_df,
                        reference_table_file_name=reference_table_file_name,
                        unique_topics_table_file_name=unique_topics_table_file_name,
                        in_excel_sheets=(
                            ",".join(in_excel_sheets)
                            if isinstance(in_excel_sheets, list)
                            else in_excel_sheets
                        ),
                        merge_sentiment="No",
                        merge_general_topics="No",
                        score_threshold=(
                            FORCE_ZERO_SHOT_FUZZY_THRESHOLD
                            if force_zero_shot_radio == "Yes"
                            else 95
                        ),
                        in_data_files=None,
                        chosen_cols=(
                            chosen_cols
                            if isinstance(chosen_cols, list)
                            else [chosen_cols] if chosen_cols else []
                        ),
                        output_folder=output_folder,
                        deduplicate_topics="Yes",
                        output_files="False",
                        total_number_of_batches=extract_num_batches,
                        data_file_names_textbox=extract_data_file_names_textbox,
                    )
                    topics_after = existing_topic_summary_df.drop_duplicates(
                        subset=["General topic", "Subtopic"]
                    ).shape[0]
                    # Check Group values after deduplication
                    output_groups_after = (
                        existing_topic_summary_df["Group"].nunique()
                        if "Group" in existing_topic_summary_df.columns
                        else 0
                    )
                    output_ref_groups_after = (
                        existing_reference_df["Group"].nunique()
                        if "Group" in existing_reference_df.columns
                        else 0
                    )
                    if topics_after < topics_before:
                        print(
                            f"Topics deduplicated successfully after batch {latest_batch_completed}. "
                            f"Topics before: {topics_before}, Topics after: {topics_after}"
                        )
                    if topics_after > topics_before:
                        print(
                            f"WARNING: Number of topics increased from {topics_before} to {topics_after}. "
                            f"This may be due to Group column differences or new topic combinations created during deduplication. "
                            f"Input topic_summary_df had {input_groups_before} unique Group values, "
                            f"Input reference_df had {input_ref_groups_before} unique Group values. "
                            f"Output topic_summary_df has {output_groups_after} unique Group values, "
                            f"Output reference_df has {output_ref_groups_after} unique Group values."
                        )
                        original_topic_summary_df.to_csv(
                            f"{output_folder}{file_name_clean}_batch_{latest_batch_completed}_original_topic_summary_df.csv",
                            index=None,
                            encoding="utf-8-sig",
                        )
                        existing_topic_summary_df.to_csv(
                            f"{output_folder}{file_name_clean}_batch_{latest_batch_completed}_deduplicated_topic_summary_df.csv",
                            index=None,
                            encoding="utf-8-sig",
                        )
                except Exception as e:
                    print(
                        f"Warning: Deduplication failed after batch {latest_batch_completed}: {str(e)}. Continuing with original topics."
                    )

                # Check if number of topics exceeds max_topics_number and use LLM deduplication if needed
                topics_after_dedup = existing_topic_summary_df.drop_duplicates(
                    subset=["General topic", "Subtopic"]
                ).shape[0]
                if topics_after_dedup > max_topics_number:
                    print(
                        f"Number of topics ({topics_after_dedup}) exceeds max_topics_number ({max_topics_number}). "
                        f"Using LLM-based deduplication after batch {latest_batch_completed}..."
                    )
                    try:
                        # Prepare file names for LLM deduplication
                        reference_table_file_name_llm = f"{file_name_clean}_batch_{latest_batch_completed}_reference_llm"
                        unique_topics_table_file_name_llm = f"{file_name_clean}_batch_{latest_batch_completed}_unique_topics_llm"

                        # Prepare in_data_files - use file_data if available, otherwise use in_data_file
                        in_data_files_for_llm_dedup = (
                            file_data if not file_data.empty else in_data_file
                        )

                        # Store topics count before LLM deduplication
                        topics_before_llm_dedup = (
                            existing_topic_summary_df.drop_duplicates(
                                subset=["General topic", "Subtopic"]
                            ).shape[0]
                        )

                        # Call deduplicate_topics_llm function
                        (
                            existing_reference_df,
                            existing_topic_summary_df,
                            _,
                            _,
                            _,
                            _,
                            _,
                            _,
                            _,
                        ) = deduplicate_topics_llm(
                            reference_df=existing_reference_df,
                            topic_summary_df=existing_topic_summary_df,
                            reference_table_file_name=reference_table_file_name_llm,
                            unique_topics_table_file_name=unique_topics_table_file_name_llm,
                            model_choice=model_choice,
                            in_api_key=in_api_key,
                            temperature=temperature,
                            model_source=model_source,
                            local_model=(
                                local_model if "local_model" in locals() else None
                            ),
                            tokenizer=tokenizer if "tokenizer" in locals() else None,
                            assistant_model=None,  # assistant_model not typically available in this scope
                            in_excel_sheets=(
                                ",".join(in_excel_sheets)
                                if isinstance(in_excel_sheets, list)
                                else in_excel_sheets
                            ),
                            merge_sentiment="No",
                            merge_general_topics="Yes",
                            in_data_files=in_data_files_for_llm_dedup,
                            chosen_cols=(
                                chosen_cols
                                if isinstance(chosen_cols, list)
                                else [chosen_cols] if chosen_cols else []
                            ),
                            output_folder=output_folder,
                            candidate_topics=None,
                            azure_endpoint=azure_endpoint_textbox,
                            output_debug_files=output_debug_files,
                            api_url=api_url,
                            aws_access_key_textbox=aws_access_key_textbox,
                            aws_secret_key_textbox=aws_secret_key_textbox,
                            aws_region_textbox=aws_region_textbox,
                            azure_api_key_textbox=azure_api_key_textbox,
                            model_name_map=model_name_map,
                            output_files="False",
                            sentiment_checkbox=sentiment_checkbox,
                        )
                        # Rebuild topic_summary_df from updated reference_df to ensure consistency
                        # This ensures the topic count reflects the actual merged state
                        if not existing_reference_df.empty:
                            existing_topic_summary_df = (
                                create_topic_summary_df_from_reference_table(
                                    existing_reference_df,
                                    sentiment_checkbox=sentiment_checkbox,
                                )
                            )

                        topics_after_llm_dedup = (
                            existing_topic_summary_df.drop_duplicates(
                                subset=["General topic", "Subtopic"]
                            ).shape[0]
                        )
                        print(
                            f"LLM-based deduplication completed successfully after batch {latest_batch_completed}. "
                            f"Number of topics before LLM deduplication: {topics_before_llm_dedup}, Number of topics after LLM deduplication: {topics_after_llm_dedup}"
                        )
                    except Exception as e:
                        print(
                            f"Warning: LLM-based deduplication failed after batch {latest_batch_completed}: {str(e)}. "
                            f"Continuing with existing topics."
                        )

            # The topic table that can be modified does not need the summary column
            # Check if DataFrame is not empty and has Summary column before dropping
            if (
                not existing_topic_summary_df.empty
                and "Summary" in existing_topic_summary_df.columns
            ):
                modifiable_topic_summary_df = existing_topic_summary_df.drop(
                    "Summary", axis=1
                )
            else:
                modifiable_topic_summary_df = existing_topic_summary_df.copy()

        out_time = f"{final_time:0.1f} seconds."

        out_message.append("All queries successfully completed in")

        final_message_out = "\n".join(out_message)
        final_message_out = final_message_out + " " + out_time

        print(final_message_out)

    # If we have extracted topics from the last batch, return the input out_message and file list to the relevant components
    if latest_batch_completed >= num_batches:

        group_combined_logged_content = [
            {
                "prompt": prompt,
                "response": summary,
                "metadata": metadata,
                "batch": batch,
                "model_choice": model_choice,
                "validated": validated,
                "group": group,
                "task_type": task_type,
                "file_name": file_name,
            }
            for prompt, summary, metadata, batch, model_choice, validated, group, task_type, file_name in zip(
                all_prompts_content,
                all_responses_content,
                all_metadata_content,
                all_batches_content,
                all_model_choice_content,
                all_validated_content,
                all_groups_content,
                all_task_type_content,
                all_file_names_content,
            )
        ]

        # VALIDATION LOOP - Run validation if enabled
        if ENABLE_VALIDATION == "True":

            # Use the standalone validation function
            (
                existing_reference_df,
                existing_topic_summary_df,
                group_combined_logged_content,
                validation_conversation_metadata_str,
            ) = validate_topics(
                file_data=file_data,
                reference_df=existing_reference_df,
                topic_summary_df=existing_topic_summary_df,
                file_name=file_name,
                chosen_cols=chosen_cols,
                batch_size=batch_size,
                model_choice=model_choice,
                in_api_key=in_api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                azure_api_key_textbox=azure_api_key_textbox,
                azure_endpoint_textbox=azure_endpoint_textbox,
                reasoning_suffix=reasoning_suffix,
                group_name=group_name,
                produce_structured_summary_radio=produce_structured_summary_radio,
                force_zero_shot_radio=force_zero_shot_radio,
                force_single_topic_radio=force_single_topic_radio,
                include_topic_confidence_radio=include_topic_confidence_radio,
                context_textbox=context_textbox,
                additional_instructions_summary_format=additional_instructions_summary_format,
                additional_validation_issues_provided=additional_validation_issues_provided,
                output_folder=output_folder,
                output_debug_files=output_debug_files,
                original_full_file_name=original_full_file_name,
                max_time_for_loop=max_time_for_loop,
                sentiment_checkbox=sentiment_checkbox,
                logged_content=group_combined_logged_content,
                api_url=api_url,
                max_topics_number=max_topics_number,
                candidate_topics=candidate_topics,
            )

            # Add validation conversation metadata to the main conversation metadata
            if validation_conversation_metadata_str:
                all_metadata_content_str = (
                    all_metadata_content_str
                    + ". "
                    + validation_conversation_metadata_str
                )

        print("Last batch reached, returning batch:", str(latest_batch_completed))

        join_file_paths = list()

        toc = time.perf_counter()
        final_time = (toc - tic) + time_taken
        out_time = f"Everything finished in {round(final_time,1)} seconds."
        print(out_time)

        print("All batches completed. Exporting outputs.")

        all_groups_logged_content = (
            all_groups_logged_content + group_combined_logged_content
        )

        # file_path_details = create_batch_file_path_details(file_name, in_column=chosen_cols)

        # Create a pivoted reference table
        existing_reference_df_pivot = convert_reference_table_to_pivot_table(
            existing_reference_df
        )

        # Save the new DataFrame to CSV
        reference_table_out_pivot_path = (
            output_folder
            + file_name_clean
            + "_final_reference_table_pivot_"
            + model_choice_clean_short
            + "_temp_"
            + str(temperature)
            + ".csv"
        )
        reference_table_out_path = (
            output_folder
            + file_name_clean
            + "_final_reference_table_"
            + model_choice_clean_short
            + "_temp_"
            + str(temperature)
            + ".csv"
        )
        topic_summary_df_out_path = (
            output_folder
            + file_name_clean
            + "_final_unique_topics_"
            + model_choice_clean_short
            + "_temp_"
            + str(temperature)
            + ".csv"
        )
        basic_response_data_out_path = (
            output_folder
            + file_name_clean
            + "_simplified_data_file_"
            + model_choice_clean_short
            + "_temp_"
            + str(temperature)
            + ".csv"
        )

        ## Response ID table mapping response numbers to topics
        # Ensure Group is present for grouped pipelines and downstream concatenation
        existing_reference_df = _dedupe_dataframe_column_names(existing_reference_df)
        existing_reference_df["Group"] = group_name

        existing_reference_df.to_csv(
            reference_table_out_path, index=None, encoding="utf-8-sig"
        )
        out_file_paths.append(reference_table_out_path)
        join_file_paths.append(reference_table_out_path)

        # Create final unique topics table from reference table to ensure consistent numbers
        final_out_topic_summary_df = create_topic_summary_df_from_reference_table(
            existing_reference_df, sentiment_checkbox=sentiment_checkbox
        )
        final_out_topic_summary_df["Group"] = group_name

        ## Unique topic list
        final_out_topic_summary_df.to_csv(
            topic_summary_df_out_path, index=None, encoding="utf-8-sig"
        )
        out_file_paths.append(topic_summary_df_out_path)

        # Outputs for markdown table output
        unique_table_df_display_table = final_out_topic_summary_df.apply(
            lambda col: col.map(lambda x: wrap_text(x, max_text_length=max_text_length))
        )

        if not _use_topic_extraction_prompts(produce_structured_summary_radio):
            unique_table_df_display_table = unique_table_df_display_table[
                ["General topic", "Subtopic", "Summary"]
            ]
            unique_table_df_display_table.rename(
                columns={"General topic": "Main heading", "Subtopic": "Subheading"},
                inplace=True,
            )
        else:
            # create_topic_summary_df_from_reference_table omits Sentiment when
            # sentiment_checkbox is "Do not assess sentiment"
            display_cols = ["General topic", "Subtopic"]
            if (
                _assess_sentiment(sentiment_checkbox)
                and "Sentiment" in unique_table_df_display_table.columns
            ):
                display_cols.append("Sentiment")
            display_cols.extend(["Number of responses", "Summary"])
            display_cols = [
                c for c in display_cols if c in unique_table_df_display_table.columns
            ]
            unique_table_df_display_table = unique_table_df_display_table[display_cols]

        unique_table_df_display_table_markdown = (
            unique_table_df_display_table.to_markdown(index=False)
        )
        if not _reference_table_has_topic_assignments(existing_reference_df):
            guardrail_status = load_guardrail_batch_status(output_folder)
            if not guardrail_status.empty:
                rejected_batches = int(guardrail_status["Batch"].nunique())
                unique_table_df_display_table_markdown, _ = (
                    _guardrail_no_assignments_ui_text(
                        rejected_batches,
                        num_batches,
                    )
                )

        # Ensure that we are only returning the final results to outputs
        out_file_paths = [x for x in out_file_paths if "_final_" in x]

        ## Response ID table mapping response numbers to topics
        existing_reference_df_pivot = _dedupe_dataframe_column_names(
            existing_reference_df_pivot
        )
        existing_reference_df_pivot["Group"] = group_name
        existing_reference_df_pivot.drop(
            ["1", "2", "3"], axis=1, errors="ignore"
        ).to_csv(reference_table_out_pivot_path, index=None, encoding="utf-8-sig")
        log_files_output_paths.append(reference_table_out_pivot_path)

        ## Create a dataframe for missing response references:
        # Assuming existing_reference_df and file_data are already defined
        # Simplify table to just responses column and the Response reference number
        basic_response_data = get_basic_response_data(file_data, chosen_cols)

        # Save simplified file data to log outputs
        pd.DataFrame(basic_response_data).drop(
            ["1", "2", "3"], axis=1, errors="ignore"
        ).to_csv(basic_response_data_out_path, index=None, encoding="utf-8-sig")
        log_files_output_paths.append(basic_response_data_out_path)

        # Note: missing_df creation moved to wrapper functions to handle grouped processing correctly
        missing_df = pd.DataFrame()

        out_file_paths = list(set(out_file_paths))
        log_files_output_paths = list(set(log_files_output_paths))

        final_out_file_paths = [
            file_path for file_path in out_file_paths if "final_" in file_path
        ]

        # The topic table that can be modified does not need the summary column
        # Check if DataFrame is not empty and has Summary column before dropping
        if (
            not final_out_topic_summary_df.empty
            and "Summary" in final_out_topic_summary_df.columns
        ):
            modifiable_topic_summary_df = final_out_topic_summary_df.drop(
                "Summary", axis=1
            )
        else:
            modifiable_topic_summary_df = final_out_topic_summary_df.copy()

        # Ensure Group column is present on the returned reference_df for wrapper aggregation
        if "Group" not in existing_reference_df.columns:
            existing_reference_df["Group"] = group_name

        return (
            unique_table_df_display_table_markdown,
            existing_topics_table,
            final_out_topic_summary_df,
            existing_reference_df,
            final_out_file_paths,
            final_out_file_paths,
            latest_batch_completed,
            log_files_output_paths,
            log_files_output_paths,
            all_metadata_content_str,
            final_time,
            final_out_file_paths,
            final_out_file_paths,
            modifiable_topic_summary_df,
            final_out_file_paths,
            join_file_paths,
            existing_reference_df_pivot,
            missing_df,
            all_groups_logged_content,
        )

    return (
        unique_table_df_display_table_markdown,
        existing_topics_table,
        existing_topic_summary_df,
        existing_reference_df,
        out_file_paths,
        out_file_paths,
        latest_batch_completed,
        log_files_output_paths,
        log_files_output_paths,
        all_metadata_content_str,
        final_time,
        out_file_paths,
        out_file_paths,
        modifiable_topic_summary_df,
        out_file_paths,
        join_file_paths,
        existing_reference_df_pivot,
        missing_df,
        all_groups_logged_content,
    )


@spaces.GPU(duration=MAX_SPACES_GPU_RUN_TIME)
def wrapper_extract_topics_per_column_value(
    grouping_col: str,
    in_data_file: Any,
    file_data: pd.DataFrame,
    initial_existing_topics_table: pd.DataFrame,
    initial_existing_reference_df: pd.DataFrame,
    initial_existing_topic_summary_df: pd.DataFrame,
    initial_unique_table_df_display_table_markdown: str,
    original_file_name: str,  # Original file name, to be modified per segment
    total_number_of_batches: int,
    in_api_key: str,
    temperature: float,
    chosen_cols: List[str],
    model_choice: str,
    candidate_topics: gr.FileData = None,
    initial_first_loop_state: bool = True,
    initial_all_metadata_content_str: str = "",
    initial_latest_batch_completed: int = 0,
    initial_time_taken: float = 0,
    initial_table_prompt: str = initial_table_prompt,
    initial_table_system_prompt: str = initial_table_system_prompt,
    add_existing_topics_system_prompt: str = add_existing_topics_system_prompt,
    add_existing_topics_prompt: str = add_existing_topics_prompt,
    number_of_prompts_used: int = 1,
    batch_size: int = 50,  # Crucial for calculating num_batches per segment
    context_textbox: str = "",
    sentiment_checkbox: str = "Negative, Neutral, or Positive",
    force_zero_shot_radio: str = "No",
    in_excel_sheets: List[str] = list(),
    force_single_topic_radio: str = "No",
    include_topic_confidence_radio: str = "Yes" if INCLUDE_TOPIC_CONFIDENCE else "No",
    produce_structured_summary_radio: str = "No",
    aws_access_key_textbox: str = "",
    aws_secret_key_textbox: str = "",
    aws_region_textbox: str = "",
    hf_api_key_textbox: str = "",
    azure_api_key_textbox: str = "",
    azure_endpoint_textbox: str = "",
    output_folder: str = OUTPUT_FOLDER,
    existing_logged_content: list = list(),
    additional_instructions_summary_format: str = "",
    additional_validation_issues_provided: str = "",
    show_previous_table: str = "Yes",
    api_url: str = None,
    force_single_topic_prompt: str = force_single_topic_prompt,
    max_tokens: int = max_tokens,
    model_name_map: dict = model_name_map,
    max_time_for_loop: int = max_time_for_loop,  # This applies per call to extract_topics
    reasoning_suffix: str = reasoning_suffix,
    CHOSEN_LOCAL_MODEL_TYPE: str = CHOSEN_LOCAL_MODEL_TYPE,
    output_debug_files: str = output_debug_files,
    model: object = None,
    tokenizer: object = None,
    assistant_model: object = None,
    max_rows: int = max_rows,
    max_topics_number: int = MAXIMUM_ALLOWED_TOPICS,
    progress=Progress(track_tqdm=True),  # type: ignore
) -> Tuple:  # Mimicking the return tuple structure of extract_topics
    """
    A wrapper function that iterates through unique values in a specified grouping column
    and calls the `extract_topics` function for each segment of the data.
    It accumulates results from each call and returns a consolidated output.

    :param grouping_col: The name of the column to group the data by.
    :param in_data_file: The input data file object (e.g., Gradio FileData).
    :param file_data: The full DataFrame containing all data.
    :param initial_existing_topics_table: Initial DataFrame of existing topics.
    :param initial_existing_reference_df: Initial DataFrame mapping responses to topics.
    :param initial_existing_topic_summary_df: Initial DataFrame summarizing topics.
    :param initial_unique_table_df_display_table_markdown: Initial markdown string for topic display.
    :param original_file_name: The original name of the input file.
    :param total_number_of_batches: The total number of batches across all data.
    :param in_api_key: API key for the chosen LLM.
    :param temperature: Temperature setting for the LLM.
    :param chosen_cols: List of columns from `file_data` to be processed.
    :param model_choice: The chosen LLM model (e.g., "Gemini", "AWS Claude").
    :param candidate_topics: Optional Gradio FileData for candidate topics (zero-shot).
    :param initial_first_loop_state: Boolean indicating if this is the very first loop iteration.
    :param initial_all_metadata_content_str: Initial metadata string for the whole conversation.
    :param initial_latest_batch_completed: The batch number completed in the previous run.
    :param initial_time_taken: Initial time taken for processing.
    :param initial_table_prompt: The initial prompt for table summarization.
    :param initial_table_system_prompt: The initial system prompt for table summarization.
    :param add_existing_topics_system_prompt: System prompt for adding existing topics.
    :param add_existing_topics_prompt: Prompt for adding existing topics.
    :param number_of_prompts_used: Number of prompts used in the LLM call.
    :param batch_size: Number of rows to process in each batch for the LLM.
    :param context_textbox: Additional context provided by the user.
    :param sentiment_checkbox: Choice for sentiment assessment (e.g., "Negative, Neutral, or Positive").
    :param force_zero_shot_radio: Option to force responses into submitted candidate topics. Only has an effect when candidate_topics is provided.
    :param in_excel_sheets: List of Excel sheet names if applicable.
    :param force_single_topic_radio: Option to force a single topic per response.
    :param produce_structured_summary_radio: Option to produce a structured summary.
    :param aws_access_key_textbox: AWS access key for Bedrock.
    :param aws_secret_key_textbox: AWS secret key for Bedrock.
    :param hf_api_key_textbox: Hugging Face API key for local models.
    :param azure_api_key_textbox: Azure/OpenAI API key for Azure/OpenAI AI Inference.
    :param output_folder: The folder where output files will be saved.
    :param existing_logged_content: A list of existing logged content.
    :param force_single_topic_prompt: Prompt for forcing a single topic.
    :param additional_instructions_summary_format: Initial instructions to guide the format for the initial summary of the topics.
    :param additional_validation_issues_provided: Additional validation issues provided by the user.
    :param show_previous_table: Whether to show the previous table ("Yes" or "No").
    :param max_tokens: Maximum tokens for LLM generation.
    :param model_name_map: Dictionary mapping model names to their properties.
    :param max_time_for_loop: Maximum time allowed for the processing loop.
    :param reasoning_suffix: Suffix to append for reasoning.
    :param CHOSEN_LOCAL_MODEL_TYPE: Type of local model chosen.
    :param output_debug_files: Whether to output debug files ("True" or "False").
    :param model: Model object for local inference.
    :param tokenizer: Tokenizer object for local inference.
    :param assistant_model: Assistant model object for local inference.
    :param max_rows: The maximum number of rows to process.
    :param progress: Gradio Progress object for tracking progress.
    :return: A tuple containing consolidated results, mimicking the return structure of `extract_topics`.
    """

    # Ensure custom model_choice is registered in model_name_map
    ensure_model_in_map(model_choice, model_name_map)

    acc_input_tokens = 0
    acc_output_tokens = 0
    acc_number_of_calls = 0
    out_message = list()

    # Logged content
    all_groups_logged_content = existing_logged_content

    # If you have a file input but no file data it hasn't yet been loaded. Load it here.
    if file_data.empty:
        print("No data table found, loading from file")
        try:
            (
                in_colnames_drop,
                in_excel_sheets,
                file_name,
                join_colnames,
                join_colnames_drop,
            ) = put_columns_in_df(in_data_file)
            file_data, file_name, num_batches = load_in_data_file(
                in_data_file, chosen_cols, batch_size_default, in_excel_sheets
            )
        except Exception as e:
            out_message = "Could not load in data file due to: " + str(e)
            print(out_message)
            raise Exception(out_message)

    if file_data.shape[0] > max_rows:
        out_message = (
            "Your data has more than "
            + str(max_rows)
            + " rows, which has been set as the maximum in the application configuration."
        )
        print(out_message)
        raise Exception(out_message)

    if grouping_col is None:
        print("No grouping column found")
        file_data["group_col"] = "All"
        grouping_col = "group_col"

    if grouping_col not in file_data.columns:
        raise ValueError(f"Selected column '{grouping_col}' not found in file_data.")

    unique_values = file_data[grouping_col].unique()

    if len(unique_values) > MAX_GROUPS:
        print(
            f"Warning: More than {MAX_GROUPS} unique values found in '{grouping_col}'. Processing only the first {MAX_GROUPS}."
        )
        unique_values = unique_values[:MAX_GROUPS]

    # Initialise accumulators for results across all unique values
    # DataFrames are built upon iteratively
    acc_topics_table = initial_existing_topics_table.copy()
    acc_reference_df = initial_existing_reference_df.copy()
    acc_topic_summary_df = initial_existing_topic_summary_df.copy()
    acc_reference_df_pivot = pd.DataFrame()
    acc_missing_df = pd.DataFrame()

    # Lists are extended
    acc_out_file_paths = list()
    acc_log_files_output_paths = list()
    acc_join_file_paths = (
        list()
    )  # join_file_paths seems to be overwritten, so maybe last one or extend? Let's extend.

    # Single value outputs - typically the last one is most relevant, or sum for time
    acc_markdown_output = initial_unique_table_df_display_table_markdown
    acc_latest_batch_completed = (
        initial_latest_batch_completed  # From the last segment processed
    )
    acc_all_metadata_content = initial_all_metadata_content_str
    acc_total_time_taken = float(initial_time_taken)
    acc_gradio_df = gr.Dataframe(value=pd.DataFrame())  # type: ignore # Placeholder for the last Gradio DF
    acc_logged_content = list()

    wrapper_first_loop = initial_first_loop_state
    last_segment_error = None

    if len(unique_values) == 1:
        # If only one unique value, no need for progress bar, iterate directly
        loop_object = unique_values
    else:
        # If multiple unique values, use tqdm progress bar
        loop_object = progress.tqdm(
            unique_values, desc="Analysing group", unit="groups"
        )

    for i, group_value in enumerate(loop_object):
        print(
            f"\nProcessing group: {grouping_col} = {group_value} ({i+1}/{len(unique_values)})"
        )

        filtered_file_data = file_data.copy()

        filtered_file_data = filtered_file_data[
            filtered_file_data[grouping_col] == group_value
        ]

        if filtered_file_data.empty:
            print(f"No data for {grouping_col} = {group_value}. Skipping.")
            continue

        # Calculate num_batches for this specific segment
        current_num_batches = (len(filtered_file_data) + batch_size - 1) // batch_size

        # Modify file_name to be unique for this segment's outputs
        # _grp_{clean_column_name(grouping_col, max_length=15)}
        segment_file_name = f"{clean_column_name(original_file_name, max_length=15)}_{clean_column_name(str(group_value), max_length=15).replace(' ','_')}"

        # Determine first_loop_state for this call to extract_topics
        # It's True only if this is the very first segment *and* the wrapper was told it's the first loop.
        # For subsequent segments, it's False, as we are building on accumulated DFs.
        current_first_loop_state = wrapper_first_loop if i == 0 else False

        # latest_batch_completed for extract_topics should be 0 for each new segment,
        # as it processes the new filtered_file_data from its beginning.
        # However, if it's the very first call, respect initial_latest_batch_completed.
        current_latest_batch_completed = (
            initial_latest_batch_completed if i == 0 and wrapper_first_loop else 0
        )

        # Call extract_topics for the current segment
        try:
            (
                seg_markdown,
                seg_topics_table,
                seg_topic_summary_df,
                seg_reference_df,
                seg_out_files1,
                _seg_out_files2,  # Often same as 1
                seg_batch_completed,  # Specific to this segment's run
                seg_log_files1,
                _seg_log_files2,  # Often same as 1
                seg_conversation_metadata,
                seg_time_taken,
                _seg_out_files3,  # Often same as 1
                _seg_out_files4,  # Often same as 1
                seg_gradio_df,
                _seg_out_files5,  # Often same as 1
                seg_join_files,
                seg_reference_df_pivot,
                seg_missing_df,
                seg_logged_content,
            ) = extract_topics(
                in_data_file=in_data_file,
                file_data=filtered_file_data,
                existing_topics_table=pd.DataFrame(),  # acc_topics_table.copy(), # Pass the accumulated table
                existing_reference_df=pd.DataFrame(),  # acc_reference_df.copy(), # Pass the accumulated table
                existing_topic_summary_df=pd.DataFrame(),  # acc_topic_summary_df.copy(), # Pass the accumulated table
                unique_table_df_display_table_markdown="",  # extract_topics will generate this
                file_name=segment_file_name,
                num_batches=current_num_batches,
                in_api_key=in_api_key,
                temperature=temperature,
                chosen_cols=chosen_cols,
                model_choice=model_choice,
                candidate_topics=candidate_topics,
                latest_batch_completed=current_latest_batch_completed,  # Reset for each new segment's internal batching
                out_message=list(),  # Fresh for each call
                out_file_paths=list(),  # Fresh for each call
                log_files_output_paths=list(),  # Fresh for each call
                first_loop_state=current_first_loop_state,  # True only for the very first iteration of wrapper
                all_metadata_content_str="",  # Fresh for each call
                initial_table_prompt=initial_table_prompt,
                initial_table_system_prompt=initial_table_system_prompt,
                add_existing_topics_system_prompt=add_existing_topics_system_prompt,
                add_existing_topics_prompt=add_existing_topics_prompt,
                number_of_prompts_used=number_of_prompts_used,
                batch_size=batch_size,
                context_textbox=context_textbox,
                time_taken=0,  # Time taken for this specific call, wrapper sums it.
                sentiment_checkbox=sentiment_checkbox,
                force_zero_shot_radio=force_zero_shot_radio,
                in_excel_sheets=in_excel_sheets,
                force_single_topic_radio=force_single_topic_radio,
                include_topic_confidence_radio=include_topic_confidence_radio,
                output_folder=output_folder,
                force_single_topic_prompt=force_single_topic_prompt,
                group_name=group_value,
                produce_structured_summary_radio=produce_structured_summary_radio,
                aws_access_key_textbox=aws_access_key_textbox,
                aws_secret_key_textbox=aws_secret_key_textbox,
                aws_region_textbox=aws_region_textbox,
                hf_api_key_textbox=hf_api_key_textbox,
                azure_api_key_textbox=azure_api_key_textbox,
                azure_endpoint_textbox=azure_endpoint_textbox,
                max_tokens=max_tokens,
                model_name_map=model_name_map,
                max_time_for_loop=max_time_for_loop,
                CHOSEN_LOCAL_MODEL_TYPE=CHOSEN_LOCAL_MODEL_TYPE,
                output_debug_files=output_debug_files,
                reasoning_suffix=reasoning_suffix,
                model=model,
                tokenizer=tokenizer,
                assistant_model=assistant_model,
                max_rows=max_rows,
                existing_logged_content=all_groups_logged_content,
                original_full_file_name=original_file_name,
                additional_instructions_summary_format=additional_instructions_summary_format,
                additional_validation_issues_provided=additional_validation_issues_provided,
                api_url=api_url,
                max_topics_number=max_topics_number,
                progress=progress,
            )

            # Aggregate results
            # The DFs returned by extract_topics are already cumulative for *its own run*.
            # We now make them cumulative for the *wrapper's run*.
            # Reset indices and drop duplicate column labels before concatenation
            if not acc_reference_df.empty:
                acc_reference_df = _dedupe_dataframe_column_names(
                    acc_reference_df
                ).reset_index(drop=True)
            if not seg_reference_df.empty:
                seg_reference_df = _dedupe_dataframe_column_names(
                    seg_reference_df
                ).reset_index(drop=True)
            acc_reference_df = pd.concat(
                [acc_reference_df, seg_reference_df], ignore_index=True
            )

            if not acc_topic_summary_df.empty:
                acc_topic_summary_df = _dedupe_dataframe_column_names(
                    acc_topic_summary_df
                ).reset_index(drop=True)
            if not seg_topic_summary_df.empty:
                seg_topic_summary_df = _dedupe_dataframe_column_names(
                    seg_topic_summary_df
                ).reset_index(drop=True)
            acc_topic_summary_df = pd.concat(
                [acc_topic_summary_df, seg_topic_summary_df], ignore_index=True
            )

            if not acc_reference_df_pivot.empty:
                acc_reference_df_pivot = _dedupe_dataframe_column_names(
                    acc_reference_df_pivot
                ).reset_index(drop=True)
            if not seg_reference_df_pivot.empty:
                seg_reference_df_pivot = _dedupe_dataframe_column_names(
                    seg_reference_df_pivot
                ).reset_index(drop=True)
            acc_reference_df_pivot = pd.concat(
                [acc_reference_df_pivot, seg_reference_df_pivot], ignore_index=True
            )

            if not acc_missing_df.empty:
                acc_missing_df = acc_missing_df.reset_index(drop=True)
            if not seg_missing_df.empty:
                seg_missing_df = seg_missing_df.reset_index(drop=True)
            acc_missing_df = pd.concat(
                [acc_missing_df, seg_missing_df], ignore_index=True
            )

            # For lists, extend. Use set to remove duplicates if paths might be re-added.
            acc_out_file_paths.extend(
                f for f in seg_out_files1 if f not in acc_out_file_paths
            )
            acc_log_files_output_paths.extend(
                f for f in seg_log_files1 if f not in acc_log_files_output_paths
            )
            acc_join_file_paths.extend(
                f for f in seg_join_files if f not in acc_join_file_paths
            )

            acc_markdown_output = seg_markdown  # Keep the latest markdown
            acc_latest_batch_completed = seg_batch_completed  # Keep latest batch count
            acc_all_metadata_content += (
                ("\n---\n" if acc_all_metadata_content else "")
                + f"Segment {grouping_col}={group_value}:\n"
                + seg_conversation_metadata
            )
            acc_total_time_taken += float(seg_time_taken)
            acc_gradio_df = seg_gradio_df  # Keep the latest Gradio DF
            acc_logged_content.extend(seg_logged_content)

            print(
                f"Group {grouping_col} = {group_value} processed. Time: {seg_time_taken:.2f}s"
            )

        except Exception as e:
            print(f"Error processing segment {grouping_col} = {group_value}: {e}")
            traceback.print_exc()
            last_segment_error = e
            # Optionally, decide if you want to continue with other segments or stop
            # For now, it will continue
            continue

    if acc_reference_df.empty and last_segment_error is not None:
        raise last_segment_error

    overall_file_name = clean_column_name(original_file_name, max_length=20)
    model_choice_clean = model_name_map[model_choice]["short_name"]
    model_choice_clean_short = clean_column_name(
        model_choice_clean, max_length=20, front_characters=False
    )
    column_clean = clean_column_name(chosen_cols, max_length=20)

    # Need to join "Topic number" onto acc_reference_df
    # If any blanks, there is an issue somewhere, drop and redo
    if "Topic number" in acc_reference_df.columns:
        try:
            # Convert to numeric first to avoid dtype issues with object arrays
            topic_num_series = pd.to_numeric(
                acc_reference_df["Topic number"], errors="coerce"
            )
            if topic_num_series.isnull().any():
                acc_reference_df = acc_reference_df.drop("Topic number", axis=1)
        except (TypeError, ValueError):
            # If conversion fails, drop the column to be safe
            acc_reference_df = acc_reference_df.drop("Topic number", axis=1)

    if "Topic number" not in acc_reference_df.columns:
        if "Topic number" in acc_topic_summary_df.columns:
            if "General topic" in acc_topic_summary_df.columns:
                on_cols, summary_cols = _merge_topic_number_keys(
                    sentiment_checkbox, acc_reference_df, acc_topic_summary_df
                )
                if on_cols and summary_cols:
                    acc_reference_df = acc_reference_df.merge(
                        acc_topic_summary_df[summary_cols],
                        on=on_cols,
                        how="left",
                    )
                # Sort output dataframes
                acc_reference_df["Response ID"] = (
                    acc_reference_df["Response ID"].astype(float).astype(int)
                )
                acc_reference_df["Start row of group"] = acc_reference_df[
                    "Start row of group"
                ].astype(int)
                grp_ref_sort_cols = [
                    "Group",
                    "Start row of group",
                    "Response ID",
                    "General topic",
                    "Subtopic",
                ]
                if (
                    _assess_sentiment(sentiment_checkbox)
                    and "Sentiment" in acc_reference_df.columns
                ):
                    grp_ref_sort_cols.append("Sentiment")
                acc_reference_df.sort_values(grp_ref_sort_cols, inplace=True)
            elif "Main heading" in acc_topic_summary_df.columns:
                acc_reference_df = acc_reference_df.merge(
                    acc_topic_summary_df[
                        ["Main heading", "Subheading", "Topic number"]
                    ],
                    on=["Main heading", "Subheading"],
                    how="left",
                )
                # Sort output dataframes
                acc_reference_df["Response ID"] = (
                    acc_reference_df["Response ID"].astype(float).astype(int)
                )
                acc_reference_df["Start row of group"] = acc_reference_df[
                    "Start row of group"
                ].astype(int)
                acc_reference_df.sort_values(
                    [
                        "Group",
                        "Start row of group",
                        "Response ID",
                        "Main heading",
                        "Subheading",
                        "Topic number",
                    ],
                    inplace=True,
                )

    if "General topic" in acc_topic_summary_df.columns:
        acc_topic_summary_df["Number of responses"] = acc_topic_summary_df[
            "Number of responses"
        ].astype(int)
        grp_topic_sort_cols = [
            "Group",
            "Number of responses",
            "General topic",
            "Subtopic",
        ]
        grp_topic_sort_asc = [True, False, True, True]
        if (
            _assess_sentiment(sentiment_checkbox)
            and "Sentiment" in acc_topic_summary_df.columns
        ):
            grp_topic_sort_cols.append("Sentiment")
            grp_topic_sort_asc.append(True)
        acc_topic_summary_df.sort_values(
            grp_topic_sort_cols,
            ascending=grp_topic_sort_asc,
            inplace=True,
        )
    elif "Main heading" in acc_topic_summary_df.columns:
        acc_topic_summary_df["Number of responses"] = acc_topic_summary_df[
            "Number of responses"
        ].astype(int)
        acc_topic_summary_df.sort_values(
            [
                "Group",
                "Number of responses",
                "Main heading",
                "Subheading",
                "Topic number",
            ],
            ascending=[True, False, True, True, True],
            inplace=True,
        )

    if "Group" in acc_reference_df.columns:
        # Create missing references dataframe using consolidated data from all groups
        # This ensures we correctly identify missing references across all groups
        # Get all basic_response_data from all groups
        all_basic_response_data = list()
        for logged_item in acc_logged_content:
            if "basic_response_data" in logged_item:
                all_basic_response_data.extend(logged_item["basic_response_data"])

        if all_basic_response_data:
            all_basic_response_df = pd.DataFrame(all_basic_response_data)
            acc_missing_df = create_missing_references_df(
                all_basic_response_df, acc_reference_df
            )
        else:
            # Fallback: if no logged content, create empty missing_df
            acc_missing_df = pd.DataFrame(
                columns=["Missing Response ID", "Response Character Count"]
            )

        acc_reference_df_path = (
            output_folder
            + overall_file_name
            + "_col_"
            + column_clean
            + "_all_final_reference_table_"
            + model_choice_clean_short
            + ".csv"
        )
        acc_topic_summary_df_path = (
            output_folder
            + overall_file_name
            + "_col_"
            + column_clean
            + "_all_final_unique_topics_"
            + model_choice_clean_short
            + ".csv"
        )
        acc_reference_df_pivot_path = (
            output_folder
            + overall_file_name
            + "_col_"
            + column_clean
            + "_all_final_reference_pivot_"
            + model_choice_clean_short
            + ".csv"
        )
        acc_missing_df_path = (
            output_folder
            + overall_file_name
            + "_col_"
            + column_clean
            + "_all_missing_df_"
            + model_choice_clean_short
            + ".csv"
        )

        acc_reference_df.drop(["1", "2", "3"], axis=1, errors="ignore").to_csv(
            acc_reference_df_path, index=None, encoding="utf-8-sig"
        )
        acc_topic_summary_df.drop(["1", "2", "3"], axis=1, errors="ignore").to_csv(
            acc_topic_summary_df_path, index=None, encoding="utf-8-sig"
        )
        acc_reference_df_pivot.drop(["1", "2", "3"], axis=1, errors="ignore").to_csv(
            acc_reference_df_pivot_path, index=None, encoding="utf-8-sig"
        )
        acc_missing_df.drop(["1", "2", "3"], axis=1, errors="ignore").to_csv(
            acc_missing_df_path, index=None, encoding="utf-8-sig"
        )

        acc_log_files_output_paths.append(acc_missing_df_path)

        # Remove the existing output file list and replace with the updated concatenated outputs
        substring_list_to_remove = [
            "_final_reference_table_pivot_",
            "_final_reference_table_",
            "_final_unique_topics_",
        ]
        acc_out_file_paths = [
            x
            for x in acc_out_file_paths
            if not any(sub in x for sub in substring_list_to_remove)
        ]

        acc_out_file_paths.extend([acc_reference_df_path, acc_topic_summary_df_path])

        # Outputs for markdown table output
        unique_table_df_display_table = acc_topic_summary_df.apply(
            lambda col: col.map(lambda x: wrap_text(x, max_text_length=max_text_length))
        )
        if not _use_topic_extraction_prompts(produce_structured_summary_radio):
            unique_table_df_display_table = unique_table_df_display_table[
                ["General topic", "Subtopic", "Summary", "Group"]
            ]
            unique_table_df_display_table.rename(
                columns={"General topic": "Main heading", "Subtopic": "Subheading"},
                inplace=True,
            )
            acc_markdown_output = unique_table_df_display_table.to_markdown(index=False)
        else:
            display_cols = [
                "General topic",
                "Subtopic",
                "Number of responses",
                "Summary",
                "Group",
            ]
            if (
                _assess_sentiment(sentiment_checkbox)
                and "Sentiment" in unique_table_df_display_table.columns
            ):
                display_cols.insert(2, "Sentiment")

            acc_markdown_output = unique_table_df_display_table[
                display_cols
            ].to_markdown(index=False)

    guardrail_ui_notice_plain = None
    if not _reference_table_has_topic_assignments(acc_reference_df):
        guardrail_status = load_guardrail_batch_status(output_folder)
        if not guardrail_status.empty:
            rejected_batches = int(guardrail_status["Batch"].nunique())
            acc_markdown_output, guardrail_ui_notice_plain = (
                _guardrail_no_assignments_ui_text(
                    rejected_batches,
                    total_number_of_batches,
                )
            )

    acc_input_tokens, acc_output_tokens, acc_number_of_calls = (
        calculate_tokens_from_metadata(
            acc_all_metadata_content, model_choice, model_name_map
        )
    )

    out_message = "\n".join(out_message)
    if guardrail_ui_notice_plain:
        out_message = guardrail_ui_notice_plain + "\n\n" + out_message
    out_message = (
        out_message
        + " "
        + f"Topic extraction finished processing all groups. Total time: {acc_total_time_taken:.2f}s"
    )
    print(out_message)

    out_logged_content_df_path = safe_output_file_path(
        output_folder,
        (
            overall_file_name
            + "_col_"
            + column_clean
            + "_logs_"
            + model_choice_clean_short
            + ".json"
        ),
        allowed_root=OUTPUT_FOLDER,
    )

    with open(
        out_logged_content_df_path, "w", encoding="utf-8-sig", errors="replace"
    ) as f:
        f.write(json.dumps(acc_logged_content))

    acc_log_files_output_paths.append(out_logged_content_df_path)

    # The return signature should match extract_topics.
    # The aggregated lists will be returned in the multiple slots.
    return (
        acc_markdown_output,
        acc_topics_table,
        acc_topic_summary_df,
        acc_reference_df,
        acc_out_file_paths,  # Slot 1 for out_file_paths
        acc_out_file_paths,  # Slot 2 for out_file_paths
        acc_latest_batch_completed,  # From the last successfully processed segment
        acc_log_files_output_paths,  # Slot 1 for log_files_output_paths
        acc_log_files_output_paths,  # Slot 2 for log_files_output_paths
        acc_all_metadata_content,
        acc_total_time_taken,
        acc_out_file_paths,  # Slot 3
        acc_out_file_paths,  # Slot 4
        acc_gradio_df,  # Last Gradio DF
        acc_out_file_paths,  # Slot 5
        acc_join_file_paths,
        acc_missing_df,
        acc_input_tokens,
        acc_output_tokens,
        acc_number_of_calls,
        out_message,
        acc_logged_content,
    )


def discover_topics_from_sample(
    grouping_col: str,
    in_data_file: Any,
    file_data: pd.DataFrame,
    original_file_name: str,
    total_number_of_batches: int,
    in_api_key: str,
    temperature: float,
    chosen_cols: List[str],
    model_choice: str,
    candidate_topics: gr.FileData = None,
    sample_fraction_percent: float = 20,
    random_seed: int = LLM_SEED,
    context_textbox: str = "",
    sentiment_checkbox: str = "Negative, Neutral, or Positive",
    force_zero_shot_radio: str = "No",
    in_excel_sheets: List[str] = list(),
    force_single_topic_radio: str = "No",
    include_topic_confidence_radio: str = "Yes" if INCLUDE_TOPIC_CONFIDENCE else "No",
    produce_structured_summary_radio: str = "No",
    aws_access_key_textbox: str = "",
    aws_secret_key_textbox: str = "",
    aws_region_textbox: str = "",
    hf_api_key_textbox: str = "",
    azure_api_key_textbox: str = "",
    azure_endpoint_textbox: str = "",
    output_folder: str = OUTPUT_FOLDER,
    initial_table_prompt: str = "",
    initial_table_system_prompt: str = "",
    add_existing_topics_system_prompt: str = "",
    add_existing_topics_prompt: str = "",
    number_of_prompts_used: int = 1,
    batch_size: int = 5,
    additional_instructions_summary_format: str = "",
    additional_validation_issues_provided: str = "",
    show_previous_table: str = "Yes",
    api_url: str = None,
    force_single_topic_prompt: str = "",
    max_tokens: int = LLM_MAX_NEW_TOKENS,
    model_name_map: dict = model_name_map,
    max_time_for_loop: int = max_time_for_loop,
    reasoning_suffix: str = REASONING_SUFFIX,
    CHOSEN_LOCAL_MODEL_TYPE: str = CHOSEN_LOCAL_MODEL_TYPE,
    output_debug_files: str = output_debug_files,
    model: object = None,
    tokenizer: object = None,
    assistant_model: object = None,
    max_rows: int = max_rows,
    max_topics_number: int = MAXIMUM_ALLOWED_TOPICS,
    progress=Progress(track_tqdm=True),
) -> Tuple:
    """
    Run topic extraction on a random subsample and write a suggested-topics CSV
    for reuse in a full-data analysis.
    """
    ensure_model_in_map(model_choice, model_name_map)

    warnings: list[str] = []
    if not _use_topic_extraction_prompts(produce_structured_summary_radio):
        raise ValueError(
            "Topic discovery cannot run with structured summaries enabled. "
            "Set 'Ask the model to produce structured summaries' to No."
        )

    if has_submitted_candidate_topics(candidate_topics):
        warnings.append(
            "Uploaded candidate topics were ignored for this discovery run."
        )

    try:
        sample_fraction_percent = float(sample_fraction_percent)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"sample_fraction_percent must be a number between 1 and 100, got {sample_fraction_percent!r}"
        ) from exc

    if sample_fraction_percent <= 0 or sample_fraction_percent > 100:
        raise ValueError(
            f"sample_fraction_percent must be between 1 and 100, got {sample_fraction_percent}"
        )

    sample_fraction = sample_fraction_percent / 100.0
    random_seed = int(random_seed)

    if file_data.empty:
        (
            in_colnames_drop,
            in_excel_sheets,
            file_name,
            join_colnames,
            join_colnames_drop,
        ) = put_columns_in_df(in_data_file)
        file_data, file_name, total_number_of_batches = load_in_data_file(
            in_data_file, chosen_cols, batch_size, in_excel_sheets
        )
    else:
        file_name = original_file_name

    if file_data.empty:
        raise ValueError("No data available for topic discovery.")

    original_row_count = len(file_data)
    group_col_for_sampling = grouping_col if grouping_col else None

    sampled_df, sample_metadata = subsample_responses_for_topic_discovery(
        file_data=file_data,
        sample_fraction=sample_fraction,
        random_seed=random_seed,
        group_col=group_col_for_sampling,
    )

    manifest_df = sampled_df.copy()
    sampled_df = sampled_df.drop(
        columns=["_discovery_original_row_index"], errors="ignore"
    )

    wrapper_results = wrapper_extract_topics_per_column_value(
        grouping_col=grouping_col,
        in_data_file=in_data_file,
        file_data=sampled_df,
        initial_existing_topics_table=pd.DataFrame(),
        initial_existing_reference_df=pd.DataFrame(),
        initial_existing_topic_summary_df=pd.DataFrame(),
        initial_unique_table_df_display_table_markdown="",
        original_file_name=file_name,
        total_number_of_batches=max(
            1, (len(sampled_df) + batch_size - 1) // batch_size
        ),
        in_api_key=in_api_key,
        temperature=temperature,
        chosen_cols=chosen_cols,
        model_choice=model_choice,
        candidate_topics=None,
        initial_first_loop_state=True,
        initial_all_metadata_content_str="",
        initial_latest_batch_completed=0,
        initial_time_taken=0,
        initial_table_prompt=initial_table_prompt,
        initial_table_system_prompt=initial_table_system_prompt,
        add_existing_topics_system_prompt=add_existing_topics_system_prompt,
        add_existing_topics_prompt=add_existing_topics_prompt,
        number_of_prompts_used=number_of_prompts_used,
        batch_size=batch_size,
        context_textbox=context_textbox,
        sentiment_checkbox=sentiment_checkbox,
        force_zero_shot_radio=force_zero_shot_radio,
        in_excel_sheets=in_excel_sheets,
        force_single_topic_radio=force_single_topic_radio,
        include_topic_confidence_radio=include_topic_confidence_radio,
        produce_structured_summary_radio="No",
        aws_access_key_textbox=aws_access_key_textbox,
        aws_secret_key_textbox=aws_secret_key_textbox,
        aws_region_textbox=aws_region_textbox,
        hf_api_key_textbox=hf_api_key_textbox,
        azure_api_key_textbox=azure_api_key_textbox,
        azure_endpoint_textbox=azure_endpoint_textbox,
        output_folder=output_folder,
        existing_logged_content=list(),
        additional_instructions_summary_format=additional_instructions_summary_format,
        additional_validation_issues_provided=additional_validation_issues_provided,
        show_previous_table=show_previous_table,
        api_url=api_url,
        force_single_topic_prompt=force_single_topic_prompt,
        max_tokens=max_tokens,
        model_name_map=model_name_map,
        max_time_for_loop=max_time_for_loop,
        reasoning_suffix=reasoning_suffix,
        CHOSEN_LOCAL_MODEL_TYPE=CHOSEN_LOCAL_MODEL_TYPE,
        output_debug_files=output_debug_files,
        model=model,
        tokenizer=tokenizer,
        assistant_model=assistant_model,
        max_rows=max_rows,
        max_topics_number=max_topics_number,
        progress=progress,
    )

    acc_topic_summary_df = wrapper_results[2]
    chosen_col_str = resolve_column_name(chosen_cols)
    file_name_cleaned = clean_column_name(
        file_name, max_length=20, front_characters=True
    )
    in_column_cleaned = clean_column_name(chosen_col_str, max_length=20)
    model_choice_clean_short = clean_column_name(
        model_name_map[model_choice]["short_name"],
        max_length=20,
        front_characters=False,
    )
    pct_label = int(round(sample_fraction_percent))

    discovery_base = (
        f"{file_name_cleaned}_col_{in_column_cleaned}_{model_choice_clean_short}"
        f"_discovery_sample{pct_label}"
    )
    discovery_topics_csv_path = output_folder + discovery_base + "_suggested_topics.csv"
    discovery_manifest_csv_path = output_folder + discovery_base + "_manifest.csv"

    discovery_csv_path = write_candidate_topics_csv(
        acc_topic_summary_df, discovery_topics_csv_path
    )
    if not discovery_csv_path:
        raise ValueError(
            "Topic discovery completed but no General topic / Subtopic pairs were found."
        )

    write_topic_discovery_manifest_csv(
        manifest_df,
        discovery_manifest_csv_path,
        group_col=group_col_for_sampling,
    )

    discovery_message = (
        f"Topic discovery complete: {sample_metadata['sampled_rows']} of "
        f"{original_row_count} responses sampled ({pct_label}%, seed {random_seed}). "
        "Upload the suggested topics CSV and run a full extraction with suggested topics."
    )
    if warnings:
        discovery_message = " ".join(warnings) + " " + discovery_message

    out_message = wrapper_results[-2]
    if isinstance(out_message, str):
        combined_message = discovery_message + " " + out_message
    else:
        combined_message = discovery_message

    acc_out_file_paths = list(wrapper_results[4])
    for extra_path in [discovery_csv_path, discovery_manifest_csv_path]:
        if extra_path not in acc_out_file_paths:
            acc_out_file_paths.append(extra_path)

    return (
        wrapper_results[0],
        wrapper_results[1],
        wrapper_results[2],
        wrapper_results[3],
        acc_out_file_paths,
        acc_out_file_paths,
        wrapper_results[6],
        wrapper_results[7],
        wrapper_results[8],
        wrapper_results[9],
        wrapper_results[10],
        acc_out_file_paths,
        acc_out_file_paths,
        wrapper_results[13],
        acc_out_file_paths,
        wrapper_results[15],
        wrapper_results[16],
        wrapper_results[17],
        wrapper_results[18],
        wrapper_results[19],
        combined_message,
        wrapper_results[21],
        discovery_csv_path,
    )


@spaces.GPU(duration=MAX_SPACES_GPU_RUN_TIME)
def discover_topics_from_sample_wrapper(
    grouping_col: str,
    in_data_file: Any,
    file_data: pd.DataFrame,
    original_file_name: str,
    total_number_of_batches: int,
    in_api_key: str,
    temperature: float,
    chosen_cols: List[str],
    model_choice: str,
    candidate_topics: gr.FileData = None,
    sample_fraction_percent: float = 20,
    random_seed: int = LLM_SEED,
    context_textbox: str = "",
    sentiment_checkbox: str = "Negative, Neutral, or Positive",
    force_zero_shot_radio: str = "No",
    in_excel_sheets: List[str] = list(),
    force_single_topic_radio: str = "No",
    include_topic_confidence_radio: str = "Yes" if INCLUDE_TOPIC_CONFIDENCE else "No",
    produce_structured_summary_radio: str = "No",
    aws_access_key_textbox: str = "",
    aws_secret_key_textbox: str = "",
    aws_region_textbox: str = "",
    hf_api_key_textbox: str = "",
    azure_api_key_textbox: str = "",
    azure_endpoint_textbox: str = "",
    output_folder: str = OUTPUT_FOLDER,
    initial_table_prompt: str = "",
    initial_table_system_prompt: str = "",
    add_existing_topics_system_prompt: str = "",
    add_existing_topics_prompt: str = "",
    number_of_prompts_used: int = 1,
    batch_size: int = 5,
    additional_instructions_summary_format: str = "",
    additional_validation_issues_provided: str = "",
    show_previous_table: str = "Yes",
    api_url: str = None,
    max_topics_number: int = MAXIMUM_ALLOWED_TOPICS,
    progress=Progress(track_tqdm=True),
) -> Tuple:
    """Gradio wrapper for discover_topics_from_sample with app-compatible outputs."""
    results = discover_topics_from_sample(
        grouping_col=grouping_col,
        in_data_file=in_data_file,
        file_data=file_data,
        original_file_name=original_file_name,
        total_number_of_batches=total_number_of_batches,
        in_api_key=in_api_key,
        temperature=temperature,
        chosen_cols=chosen_cols,
        model_choice=model_choice,
        candidate_topics=candidate_topics,
        sample_fraction_percent=sample_fraction_percent,
        random_seed=random_seed,
        context_textbox=context_textbox,
        sentiment_checkbox=sentiment_checkbox,
        force_zero_shot_radio=force_zero_shot_radio,
        in_excel_sheets=in_excel_sheets,
        force_single_topic_radio=force_single_topic_radio,
        include_topic_confidence_radio=include_topic_confidence_radio,
        produce_structured_summary_radio=produce_structured_summary_radio,
        aws_access_key_textbox=aws_access_key_textbox,
        aws_secret_key_textbox=aws_secret_key_textbox,
        aws_region_textbox=aws_region_textbox,
        hf_api_key_textbox=hf_api_key_textbox,
        azure_api_key_textbox=azure_api_key_textbox,
        azure_endpoint_textbox=azure_endpoint_textbox,
        output_folder=output_folder,
        initial_table_prompt=initial_table_prompt,
        initial_table_system_prompt=initial_table_system_prompt,
        add_existing_topics_system_prompt=add_existing_topics_system_prompt,
        add_existing_topics_prompt=add_existing_topics_prompt,
        number_of_prompts_used=number_of_prompts_used,
        batch_size=batch_size,
        additional_instructions_summary_format=additional_instructions_summary_format,
        additional_validation_issues_provided=additional_validation_issues_provided,
        show_previous_table=show_previous_table,
        api_url=api_url,
        max_topics_number=max_topics_number,
        progress=progress,
    )

    discovery_csv_path = results[-1]
    extract_outputs = results[:-1]

    return (
        *extract_outputs,
        discovery_csv_path,
    )


def join_modified_topic_names_to_ref_table(
    modified_topic_summary_df: pd.DataFrame,
    original_topic_summary_df: pd.DataFrame,
    reference_df: pd.DataFrame,
):
    """
    Take a unique topic table that has been modified by the user, and apply the topic name changes to the long-form reference table.
    """

    # Drop rows where Number of responses is either NA or null
    modified_topic_summary_df = modified_topic_summary_df[
        ~modified_topic_summary_df["Number of responses"].isnull()
    ]
    modified_topic_summary_df.drop_duplicates(
        ["General topic", "Subtopic", "Sentiment", "Topic number"], inplace=True
    )

    # First, join the modified topics to the original topics dataframe based on index to have the modified names alongside the original names
    original_topic_summary_df_m = original_topic_summary_df.merge(
        modified_topic_summary_df[
            ["General topic", "Subtopic", "Sentiment", "Topic number"]
        ],
        on="Topic number",
        how="left",
        suffixes=("", "_mod"),
    )

    original_topic_summary_df_m.drop_duplicates(
        ["General topic", "Subtopic", "Sentiment", "Topic number"], inplace=True
    )

    # Then, join these new topic names onto the reference_df, merge based on the original names
    modified_reference_df = reference_df.merge(
        original_topic_summary_df_m[
            ["Topic number", "General Topic_mod", "Subtopic_mod", "Sentiment_mod"]
        ],
        on=["Topic number"],
        how="left",
    )

    modified_reference_df.drop(
        ["General topic", "Subtopic", "Sentiment"],
        axis=1,
        inplace=True,
        errors="ignore",
    )

    modified_reference_df.rename(
        columns={
            "General Topic_mod": "General topic",
            "Subtopic_mod": "Subtopic",
            "Sentiment_mod": "Sentiment",
        },
        inplace=True,
    )

    modified_reference_df.drop(
        ["General Topic_mod", "Subtopic_mod", "Sentiment_mod"],
        inplace=True,
        errors="ignore",
    )

    # modified_reference_df.drop_duplicates(["Response ID", "General topic", "Subtopic", "Sentiment"], inplace=True)

    modified_reference_df.sort_values(
        [
            "Start row of group",
            "Response ID",
            "General topic",
            "Subtopic",
            "Sentiment",
        ],
        inplace=True,
    )

    modified_reference_df = modified_reference_df.loc[
        :,
        [
            "Response ID",
            "General topic",
            "Subtopic",
            "Sentiment",
            "Summary",
            "Start row of group",
            "Topic number",
        ],
    ]

    # Drop rows where Response ID is either NA or null
    modified_reference_df = modified_reference_df[
        ~modified_reference_df["Response ID"].isnull()
    ]

    return modified_reference_df


# MODIFY EXISTING TABLE
def modify_existing_output_tables(
    original_topic_summary_df: pd.DataFrame,
    modifiable_topic_summary_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    text_output_file_list_state: List[str],
    output_folder: str = OUTPUT_FOLDER,
) -> Tuple:
    """
    Take a unique_topics table that has been modified, apply these new topic names to the long-form reference_df, and save both tables to file.
    """

    # Ensure text_output_file_list_state is a flat list
    if any(isinstance(i, list) for i in text_output_file_list_state):
        text_output_file_list_state = [
            item for sublist in text_output_file_list_state for item in sublist
        ]  # Flatten list

    # Extract file paths safely
    reference_files = [x for x in text_output_file_list_state if "reference" in x]
    unique_files = [x for x in text_output_file_list_state if "unique" in x]

    # Ensure files exist before accessing
    reference_file_path = (
        os.path.basename(reference_files[0]) if reference_files else None
    )
    unique_table_file_path = os.path.basename(unique_files[0]) if unique_files else None

    output_file_list = list()

    if reference_file_path and unique_table_file_path:

        reference_df = join_modified_topic_names_to_ref_table(
            modifiable_topic_summary_df, original_topic_summary_df, reference_df
        )

        ## Response ID table mapping response numbers to topics
        reference_table_file_name = reference_file_path.replace(".csv", "_mod")
        new_reference_df_file_path = output_folder + reference_table_file_name + ".csv"
        reference_df.drop(["1", "2", "3"], axis=1, errors="ignore").to_csv(
            new_reference_df_file_path, index=None, encoding="utf-8-sig"
        )
        output_file_list.append(new_reference_df_file_path)

        # Drop rows where Number of responses is NA or null
        modifiable_topic_summary_df = modifiable_topic_summary_df[
            ~modifiable_topic_summary_df["Number of responses"].isnull()
        ]

        # Convert 'Number of responses' to numeric (forcing errors to NaN if conversion fails)
        modifiable_topic_summary_df["Number of responses"] = pd.to_numeric(
            modifiable_topic_summary_df["Number of responses"], errors="coerce"
        )

        # Drop any rows where conversion failed (original non-numeric values)
        modifiable_topic_summary_df.dropna(subset=["Number of responses"], inplace=True)

        # Sort values
        modifiable_topic_summary_df.sort_values(
            ["Number of responses"], ascending=False, inplace=True
        )

        unique_table_file_name = unique_table_file_path.replace(".csv", "_mod")
        modified_unique_table_file_path = (
            output_folder + unique_table_file_name + ".csv"
        )
        modifiable_topic_summary_df.drop(
            ["1", "2", "3"], axis=1, errors="ignore"
        ).to_csv(modified_unique_table_file_path, index=None, encoding="utf-8-sig")
        output_file_list.append(modified_unique_table_file_path)

    else:
        output_file_list = text_output_file_list_state
        reference_table_file_name = reference_file_path
        unique_table_file_name = unique_table_file_path
        raise Exception("Response ID and unique topic tables not found.")

    # Outputs for markdown table output
    unique_table_df_revised_display = modifiable_topic_summary_df.apply(
        lambda col: col.map(lambda x: wrap_text(x, max_text_length=max_text_length))
    )
    deduplicated_unique_table_markdown = unique_table_df_revised_display.to_markdown(
        index=False
    )

    return (
        modifiable_topic_summary_df,
        reference_df,
        output_file_list,
        output_file_list,
        output_file_list,
        output_file_list,
        reference_table_file_name,
        unique_table_file_name,
        deduplicated_unique_table_markdown,
    )


@spaces.GPU(duration=MAX_SPACES_GPU_RUN_TIME)
def all_in_one_pipeline(
    grouping_col: str,
    in_data_files: List[str],
    file_data: pd.DataFrame,
    existing_topics_table: pd.DataFrame,
    existing_reference_df: pd.DataFrame,
    existing_topic_summary_df: pd.DataFrame,
    unique_table_df_display_table_markdown: str,
    original_file_name: str,
    total_number_of_batches: int,
    in_api_key: str,
    temperature: float,
    chosen_cols: List[str],
    model_choice: str,
    candidate_topics: gr.FileData,
    first_loop_state: bool,
    conversation_metadata_text: str,
    latest_batch_completed: int,
    time_taken_so_far: float,
    initial_table_prompt_text: str,
    initial_table_system_prompt_text: str,
    add_existing_topics_system_prompt_text: str,
    add_existing_topics_prompt_text: str,
    number_of_prompts_used: int,
    batch_size: int,
    context_text: str,
    sentiment_choice: str,
    force_zero_shot_choice: str,
    in_excel_sheets: List[str],
    force_single_topic_choice: str,
    include_topic_confidence_choice: str,
    produce_structures_summary_choice: str,
    aws_access_key_text: str,
    aws_secret_key_text: str,
    aws_region_text: str,
    hf_api_key_text: str,
    azure_api_key_text: str,
    azure_endpoint_text: str,
    output_folder: str = OUTPUT_FOLDER,
    merge_sentiment: str = "No",
    merge_general_topics: str = "Yes",
    score_threshold: int = 90,
    summarise_format: str = "",
    random_seed: int = 42,
    log_files_output_list_state: List[str] = list(),
    model_name_map_state: dict = model_name_map,
    usage_logs_location: str = "",
    existing_logged_content: list = list(),
    additional_instructions_summary_format: str = "",
    additional_validation_issues_provided: str = "",
    show_previous_table: str = "Yes",
    sample_reference_table_checkbox: bool = True,
    api_url: str = None,
    output_debug_files: str = output_debug_files,
    model: object = None,
    tokenizer: object = None,
    assistant_model: object = None,
    max_rows: int = max_rows,
    max_topics_number: int = MAXIMUM_ALLOWED_TOPICS,
    progress=Progress(track_tqdm=True),
):
    """
    Orchestrates the full All-in-one flow: extract → deduplicate → summarise → overall summary → Excel export.

    Args:
        grouping_col (str): The column used for grouping data.
        in_data_files (List[str]): List of input data file paths.
        file_data (pd.DataFrame): The input data as a pandas DataFrame.
        existing_topics_table (pd.DataFrame): DataFrame of existing topics.
        existing_reference_df (pd.DataFrame): DataFrame of existing reference data.
        existing_topic_summary_df (pd.DataFrame): DataFrame of existing topic summaries.
        unique_table_df_display_table_markdown (str): Markdown string for displaying unique topics.
        original_file_name (str): The original name of the input file.
        total_number_of_batches (int): Total number of batches for processing.
        in_api_key (str): API key for the LLM.
        temperature (float): Temperature setting for the LLM.
        chosen_cols (List[str]): List of columns chosen for analysis.
        model_choice (str): The chosen LLM model.
        candidate_topics (gr.FileData): Gradio file data for candidate topics.
        first_loop_state (bool): State indicating if it's the first loop.
        conversation_metadata_text (str): Text containing conversation metadata.
        latest_batch_completed (int): The latest batch number completed.
        time_taken_so_far (float): Cumulative time taken so far.
        initial_table_prompt_text (str): Initial prompt text for table generation.
        initial_table_system_prompt_text (str): Initial system prompt text for table generation.
        add_existing_topics_system_prompt_text (str): System prompt for adding existing topics.
        add_existing_topics_prompt_text (str): Prompt for adding existing topics.
        number_of_prompts_used (int): Number of prompts used in sequence.
        batch_size (int): Size of each processing batch.
        context_text (str): Additional context for the LLM.
        sentiment_choice (str): Choice for sentiment analysis (e.g., "Yes", "No").
        force_zero_shot_choice (str): Choice to force assignment into submitted candidate topics. Only has an effect when an initial candidate topics file/list is provided.
        in_excel_sheets (List[str]): List of sheet names in the input Excel file.
        force_single_topic_choice (str): Choice to force single topic extraction.
        produce_structures_summary_choice (str): Choice to produce structured summaries.
        aws_access_key_text (str): AWS access key.
        aws_secret_key_text (str): AWS secret key.
        hf_api_key_text (str): Hugging Face API key.
        azure_api_key_text (str): Azure/OpenAI API key.
        output_folder (str, optional): Folder to save output files. Defaults to OUTPUT_FOLDER.
        merge_sentiment (str, optional): Whether to merge sentiment. Defaults to "No".
        merge_general_topics (str, optional): Whether to merge general topics. Defaults to "Yes".
        score_threshold (int, optional): Score threshold for topic matching. Defaults to 90.
        summarise_format (str, optional): Format for summarization. Defaults to "".
        random_seed (int, optional): Random seed for reproducibility. Defaults to 42.
        log_files_output_list_state (List[str], optional): List of log file paths. Defaults to list().
        model_name_map_state (dict, optional): Mapping of model names. Defaults to model_name_map.
        usage_logs_location (str, optional): Location for usage logs. Defaults to "".
        existing_logged_content (list, optional): Existing logged content. Defaults to list().
        additional_instructions_summary_format (str, optional): Summary format for adding existing topics. Defaults to "".
        additional_validation_issues_provided (str, optional): Additional validation issues provided by the user. Defaults to "".
        show_previous_table (str, optional): Whether to show the previous table ("Yes" or "No"). Defaults to "Yes".
        sample_reference_table_checkbox (bool, optional): Whether to sample summaries before creating revised summaries.
        api_url (str, optional): API URL for inference-server models. Defaults to None.
        output_debug_files (str, optional): Whether to output debug files. Defaults to "False".
        model (object, optional): Loaded local model object. Defaults to None.
        tokenizer (object, optional): Loaded local tokenizer object. Defaults to None.
        assistant_model (object, optional): Loaded local assistant model object. Defaults to None.
        max_rows (int, optional): Maximum number of rows to process. Defaults to max_rows.
        progress (Progress, optional): Gradio Progress object for tracking. Defaults to Progress(track_tqdm=True).

    Returns:
        A tuple matching the UI components updated during the original chained flow.
    """

    # Ensure custom model_choice is registered in model_name_map_state
    ensure_model_in_map(model_choice, model_name_map_state)

    force_zero_shot_choice = effective_force_zero_shot_radio(
        force_zero_shot_choice, candidate_topics
    )

    # Load local model if it's not already loaded
    if (
        (model_name_map_state[model_choice]["source"] == "Local")
        & (RUN_LOCAL_MODEL == "1")
        & (not model)
    ):
        model = get_model()
        tokenizer = get_tokenizer()
        assistant_model = get_assistant_model()

    total_input_tokens = 0
    total_output_tokens = 0
    total_number_of_calls = 0
    total_time_taken = 0
    out_message = list()
    out_logged_content = list()

    print(
        "Analysing file: ",
        original_file_name,
        "column(s): ",
        chosen_cols,
        "with model: ",
        model_choice,
    )

    model_source = model_name_map_state[model_choice]["source"]

    # 1) Extract topics (group-aware)
    (
        display_markdown,
        out_topics_table,
        out_topic_summary_df,
        out_reference_df,
        out_file_paths_1,
        _out_file_paths_dup,
        out_latest_batch_completed,
        out_log_files,
        _out_log_files_dup,
        out_conversation_metadata,
        out_time_taken,
        out_file_paths_2,
        _out_file_paths_3,
        out_gradio_df,
        out_file_paths_4,
        out_join_files,
        out_missing_df,
        out_input_tokens,
        out_output_tokens,
        out_number_of_calls,
        out_message_text,
        out_logged_content,
    ) = wrapper_extract_topics_per_column_value(
        grouping_col=grouping_col,
        in_data_file=in_data_files,
        file_data=file_data,
        initial_existing_topics_table=existing_topics_table,
        initial_existing_reference_df=existing_reference_df,
        initial_existing_topic_summary_df=existing_topic_summary_df,
        initial_unique_table_df_display_table_markdown=unique_table_df_display_table_markdown,
        original_file_name=original_file_name,
        total_number_of_batches=total_number_of_batches,
        in_api_key=in_api_key,
        temperature=temperature,
        chosen_cols=chosen_cols,
        model_choice=model_choice,
        candidate_topics=candidate_topics,
        initial_first_loop_state=first_loop_state,
        initial_all_metadata_content_str=conversation_metadata_text,
        initial_latest_batch_completed=latest_batch_completed,
        initial_time_taken=time_taken_so_far,
        initial_table_prompt=initial_table_prompt_text,
        initial_table_system_prompt=initial_table_system_prompt_text,
        add_existing_topics_system_prompt=add_existing_topics_system_prompt_text,
        add_existing_topics_prompt=add_existing_topics_prompt_text,
        number_of_prompts_used=number_of_prompts_used,
        batch_size=batch_size,
        context_textbox=context_text,
        sentiment_checkbox=sentiment_choice,
        force_zero_shot_radio=force_zero_shot_choice,
        in_excel_sheets=in_excel_sheets,
        force_single_topic_radio=force_single_topic_choice,
        include_topic_confidence_radio=include_topic_confidence_choice,
        produce_structured_summary_radio=produce_structures_summary_choice,
        aws_access_key_textbox=aws_access_key_text,
        aws_secret_key_textbox=aws_secret_key_text,
        aws_region_textbox=aws_region_text,
        hf_api_key_textbox=hf_api_key_text,
        azure_api_key_textbox=azure_api_key_text,
        azure_endpoint_textbox=azure_endpoint_text,
        output_folder=output_folder,
        existing_logged_content=existing_logged_content,
        model_name_map=model_name_map_state,
        output_debug_files=output_debug_files,
        model=model,
        tokenizer=tokenizer,
        assistant_model=assistant_model,
        max_rows=max_rows,
        additional_instructions_summary_format=additional_instructions_summary_format,
        additional_validation_issues_provided=additional_validation_issues_provided,
        show_previous_table=show_previous_table,
        api_url=api_url,
        max_topics_number=max_topics_number,
    )

    total_input_tokens += out_input_tokens
    total_output_tokens += out_output_tokens
    total_number_of_calls += out_number_of_calls
    total_time_taken += out_time_taken
    out_message.append(out_message_text)

    # Prepare outputs after extraction, matching wrapper outputs
    topic_extraction_output_files = out_file_paths_1
    text_output_file_list_state = out_file_paths_1
    log_files_output_list_state = out_log_files

    # If producing structured summaries, return the outputs after extraction
    if produce_structures_summary_choice == "Yes" and not SKIP_ALL_SUMMARISATION:

        # Write logged content to file
        column_clean = clean_column_name(chosen_cols, max_length=20)
        model_choice_clean = model_name_map[model_choice]["short_name"]
        model_choice_clean_short = clean_column_name(
            model_choice_clean, max_length=20, front_characters=False
        )

        out_logged_content_df_path = safe_output_file_path(
            output_folder,
            (
                original_file_name
                + "_col_"
                + column_clean
                + "_logs_"
                + model_choice_clean_short
                + ".json"
            ),
            allowed_root=OUTPUT_FOLDER,
        )

        with open(
            out_logged_content_df_path, "w", encoding="utf-8-sig", errors="replace"
        ) as f:
            f.write(json.dumps(out_logged_content))

        log_files_output_list_state.append(out_logged_content_df_path)
        out_log_files.append(out_logged_content_df_path)

        # Map to the UI outputs list expected by the new single-call wiring
        return (
            display_markdown,
            out_topics_table,
            out_topic_summary_df,
            out_reference_df,
            topic_extraction_output_files,
            text_output_file_list_state,
            out_latest_batch_completed,
            out_log_files,
            log_files_output_list_state,
            out_conversation_metadata,
            total_time_taken,
            out_file_paths_1,
            list(),  # summarisation_input_files is not available yet
            out_gradio_df,
            list(),  # modification_input_files placeholder
            out_join_files,
            out_missing_df,
            total_input_tokens,
            total_output_tokens,
            total_number_of_calls,
            out_message[0],
            pd.DataFrame(),  # summary_reference_table_sample_state is not available yet
            "",  # summarised_references_markdown is not available yet
            out_topic_summary_df,
            out_reference_df,
            list(),  # summary_output_files is not available yet
            list(),  # summarised_outputs_list is not available yet
            0,  # latest_summary_completed_num is not available yet
            list(),  # overall_summarisation_input_files is not available yet
            list(),  # overall_summary_output_files is not available yet
            "",  # overall_summarised_output_markdown is not available yet
            pd.DataFrame(),  # summarised_output_df is not available yet
            out_logged_content,
        )

    # 2) Deduplication
    (
        ref_df_loaded,
        unique_df_loaded,
        latest_batch_completed_no_loop,
        deduplication_input_files_status,
        working_data_file_name_textbox,
        unique_topics_table_file_name_textbox,
    ) = load_in_previous_data_files(out_file_paths_1)

    reference_df_for_dedup = (
        ref_df_loaded if not ref_df_loaded.empty else out_reference_df
    )
    topic_summary_for_dedup = (
        unique_df_loaded if not unique_df_loaded.empty else out_topic_summary_df
    )

    skip_post_extraction = False
    guardrail_batch_status_df = load_guardrail_batch_status(output_folder)

    if not _reference_table_has_topic_assignments(reference_df_for_dedup):
        available_cols = (
            list(reference_df_for_dedup.columns)
            if reference_df_for_dedup is not None
            else []
        )
        if (
            reference_df_for_dedup is None
            or "Response ID" not in reference_df_for_dedup.columns
        ):
            raise ValueError(
                "Topic extraction produced no usable reference table "
                f"(missing 'Response ID' column; available columns: {available_cols}). "
                "Check earlier logs for markdown table parsing or segment processing "
                "errors. Cannot continue to deduplication."
            )
        if guardrail_batch_status_df.empty:
            raise ValueError(
                "Topic extraction produced no topic assignments "
                f"(reference table is empty; available columns: {available_cols}). "
                "Check earlier logs for markdown table parsing or segment processing "
                "errors. Cannot continue to deduplication."
            )
        skip_post_extraction = True
        print(
            "Topic extraction produced no topic assignments after guardrail rejections. "
            "Skipping deduplication and summarisation; Excel export can still include "
            f"{GUARDRAIL_INTERVENTIONS_SHEET_NAME}."
        )

    if skip_post_extraction:
        ref_df_after_dedup = (
            reference_df_for_dedup.copy()
            if isinstance(reference_df_for_dedup, pd.DataFrame)
            else pd.DataFrame()
        )
        unique_df_after_dedup = (
            topic_summary_for_dedup.copy()
            if isinstance(topic_summary_for_dedup, pd.DataFrame)
            else pd.DataFrame()
        )
        summarisation_input_files = list()
        log_files_output_dedup = list()
        summary_reference_table_sample_state = pd.DataFrame()
        master_unique_topics_df_revised_summaries_state = unique_df_after_dedup
        master_reference_df_revised_summaries_state = ref_df_after_dedup
        summary_output_files = list()
        summarised_outputs_list = list()
        latest_summary_completed_num = 0
        conversation_metadata_text_updated = out_conversation_metadata
        display_markdown_updated = display_markdown
        log_files_output_after_sum = list(log_files_output_list_state or [])
        overall_summarisation_input_files = list()
        overall_summary_output_files = list()
        overall_summarised_output_markdown = ""
        summarised_output_df = pd.DataFrame()
        summarised_references_markdown = ""
    else:
        skip_llm_taxonomy_dedup = force_zero_shot_choice == "Yes"
        if skip_llm_taxonomy_dedup:
            reference_df_for_dedup = apply_forced_unassessed_general_topics(
                reference_df_for_dedup, force_zero_shot_choice
            )
            topic_summary_for_dedup = apply_forced_unassessed_general_topics(
                topic_summary_for_dedup, force_zero_shot_choice
            )
            light_threshold = max(int(score_threshold), FORCE_ZERO_SHOT_FUZZY_THRESHOLD)
            print(
                "Running light fuzzy topic merge for forced zero-shot taxonomy "
                f"(threshold={light_threshold}; case, apostrophes, near-identical names)."
            )
            fuzzy_threshold = light_threshold
            fuzzy_merge_general_topics = "No"
        else:
            print("Deduplicating topic names with fuzzy matching")
            fuzzy_threshold = score_threshold
            fuzzy_merge_general_topics = merge_general_topics
        (
            ref_df_after_dedup,
            unique_df_after_dedup,
            summarisation_input_files,
            log_files_output_dedup,
            summarised_output_markdown,
        ) = deduplicate_topics(
            reference_df=reference_df_for_dedup,
            topic_summary_df=topic_summary_for_dedup,
            reference_table_file_name=working_data_file_name_textbox,
            unique_topics_table_file_name=unique_topics_table_file_name_textbox,
            in_excel_sheets=in_excel_sheets,
            merge_sentiment=merge_sentiment,
            merge_general_topics=fuzzy_merge_general_topics,
            score_threshold=fuzzy_threshold,
            in_data_files=in_data_files,
            chosen_cols=chosen_cols,
            output_folder=output_folder,
            sentiment_checkbox=sentiment_choice,
            deduplicate_topics="Yes",
        )

        # LLM-based deduplication if enabled
        if skip_llm_taxonomy_dedup:
            print(
                "Skipping LLM topic merge because force zero-shot is enabled "
                "with a submitted candidate topics list."
            )
        elif ALL_IN_ONE_USE_LLM_DEDUP:
            # Set up model source and bedrock runtime if needed

            print("Deduplicating topic names with LLM")

            # Call LLM deduplication
            (
                ref_df_after_dedup,
                unique_df_after_dedup,
                summarisation_input_files,
                log_files_output_dedup,
                summarised_output_markdown,
                dedup_input_tokens,
                dedup_output_tokens,
                dedup_number_of_calls,
                dedup_estimated_time_taken,
            ) = deduplicate_topics_llm(
                reference_df=ref_df_after_dedup,
                topic_summary_df=unique_df_after_dedup,
                reference_table_file_name=working_data_file_name_textbox,
                unique_topics_table_file_name=unique_topics_table_file_name_textbox,
                model_choice=model_choice,
                in_api_key=in_api_key,
                temperature=temperature,
                model_source=model_source,
                local_model=model,
                tokenizer=tokenizer,
                assistant_model=assistant_model,
                in_excel_sheets=in_excel_sheets,
                merge_sentiment=merge_sentiment,
                merge_general_topics=merge_general_topics,
                in_data_files=in_data_files,
                chosen_cols=chosen_cols,
                output_folder=output_folder,
                candidate_topics=candidate_topics,
                azure_endpoint=azure_endpoint_text,
                output_debug_files=output_debug_files,
                api_url=api_url,
                aws_access_key_textbox=aws_access_key_text,
                aws_secret_key_textbox=aws_secret_key_text,
                aws_region_textbox=aws_region_text,
                azure_api_key_textbox=azure_api_key_text,
                model_name_map=model_name_map_state,
                sentiment_checkbox=sentiment_choice,
            )

            # Update token counts and time taken
            total_input_tokens += dedup_input_tokens
            total_output_tokens += dedup_output_tokens
            total_number_of_calls += dedup_number_of_calls
            total_time_taken += dedup_estimated_time_taken
            out_message.append(
                f"LLM deduplication completed. Total time: {dedup_estimated_time_taken:.2f}s"
            )

        # 3) Summarisation
        (
            ref_df_loaded_2,
            unique_df_loaded_2,
            _latest_batch_completed_no_loop_2,
            _deduplication_input_files_status_2,
            _working_name_2,
            _unique_name_2,
        ) = load_in_previous_data_files(summarisation_input_files)

        (
            summary_reference_table_sample_state,
            master_unique_topics_df_revised_summaries_state,
            master_reference_df_revised_summaries_state,
            summary_output_files,
            summarised_outputs_list,
            latest_summary_completed_num,
            conversation_metadata_text_updated,
            display_markdown_updated,
            log_files_output_after_sum,
            overall_summarisation_input_files,
            input_tokens_num,
            output_tokens_num,
            number_of_calls_num,
            estimated_time_taken_number,
            output_messages_textbox,
            out_logged_content,
        ) = wrapper_summarise_output_topics_per_group(
            grouping_col=grouping_col,
            sampled_reference_table_df=ref_df_after_dedup,
            topic_summary_df=unique_df_after_dedup,
            reference_table_df=ref_df_after_dedup,
            model_choice=model_choice,
            in_api_key=in_api_key,
            temperature=temperature,
            reference_data_file_name=working_data_file_name_textbox,
            summarised_outputs=list(),
            latest_summary_completed=0,
            out_metadata_str=out_conversation_metadata,
            in_data_files=in_data_files,
            in_excel_sheets=in_excel_sheets,
            chosen_cols=chosen_cols,
            log_output_files=log_files_output_list_state,
            summarise_format_radio=summarise_format,
            output_folder=output_folder,
            context_textbox=context_text,
            aws_access_key_textbox=aws_access_key_text,
            aws_secret_key_textbox=aws_secret_key_text,
            aws_region_textbox=aws_region_text,
            model_name_map=model_name_map_state,
            hf_api_key_textbox=hf_api_key_text,
            azure_endpoint_textbox=azure_endpoint_text,
            existing_logged_content=out_logged_content,
            sample_reference_table=sample_reference_table_checkbox,
            no_of_sampled_summaries=100,
            random_seed=random_seed,
            output_debug_files=output_debug_files,
            api_url=api_url,
            additional_summary_instructions_provided=additional_instructions_summary_format,
            local_model=model,
            tokenizer=tokenizer,
            assistant_model=assistant_model,
            do_summaries=do_summaries_from_config(),
        )

        # Generate summarised_references_markdown from the sampled reference table
        summarised_references_markdown = (
            summary_reference_table_sample_state.to_markdown(index=False)
        )

        total_input_tokens += input_tokens_num
        total_output_tokens += output_tokens_num
        total_number_of_calls += number_of_calls_num
        total_time_taken += estimated_time_taken_number
        out_message.append(output_messages_textbox)

        # 4) Overall summary
        (
            _ref_df_loaded_3,
            _unique_df_loaded_3,
            _latest_batch_completed_no_loop_3,
            _deduplication_input_files_status_3,
            _working_name_3,
            _unique_name_3,
        ) = load_in_previous_data_files(overall_summarisation_input_files)

        (
            overall_summary_output_files,
            overall_summarised_output_markdown,
            summarised_output_df,
            conversation_metadata_textbox,
            input_tokens_num,
            output_tokens_num,
            number_of_calls_num,
            estimated_time_taken_number,
            output_messages_textbox,
            out_logged_content,
        ) = overall_summary(
            topic_summary_df=master_unique_topics_df_revised_summaries_state,
            model_choice=model_choice,
            in_api_key=in_api_key,
            temperature=temperature,
            reference_data_file_name=working_data_file_name_textbox,
            output_folder=output_folder,
            chosen_cols=chosen_cols,
            context_textbox=context_text,
            aws_access_key_textbox=aws_access_key_text,
            aws_secret_key_textbox=aws_secret_key_text,
            aws_region_textbox=aws_region_text,
            model_name_map=model_name_map_state,
            hf_api_key_textbox=hf_api_key_text,
            azure_endpoint_textbox=azure_endpoint_text,
            local_model=model,
            tokenizer=tokenizer,
            assistant_model=assistant_model,
            existing_logged_content=out_logged_content,
            output_debug_files=output_debug_files,
            api_url=api_url,
            do_summaries=do_summaries_from_config(),
        )

        total_input_tokens += input_tokens_num
        total_output_tokens += output_tokens_num
        total_number_of_calls += number_of_calls_num
        total_time_taken += estimated_time_taken_number
        out_message.append(output_messages_textbox)

    out_message = "\n".join(out_message)
    out_message = (
        out_message + "\n" + f"Overall time for all processes: {total_time_taken:.2f}s"
    )
    print(out_message)

    if SKIP_ALL_SUMMARISATION and (
        master_reference_df_revised_summaries_state is None
        or master_reference_df_revised_summaries_state.empty
        or master_unique_topics_df_revised_summaries_state is None
        or master_unique_topics_df_revised_summaries_state.empty
    ):
        if not ref_df_after_dedup.empty and not unique_df_after_dedup.empty:
            (
                summary_reference_table_sample_state,
                master_unique_topics_df_revised_summaries_state,
                master_reference_df_revised_summaries_state,
                *_rest,
            ) = _pass_through_summarisation_outputs(
                ref_df_after_dedup,
                unique_df_after_dedup,
                ref_df_after_dedup,
                out_logged_content if isinstance(out_logged_content, list) else list(),
            )

    # Write logged content to file
    column_clean = clean_column_name(chosen_cols, max_length=20)
    model_choice_clean = model_name_map[model_choice]["short_name"]
    model_choice_clean_short = clean_column_name(
        model_choice_clean, max_length=20, front_characters=False
    )

    out_logged_content_df_path = safe_output_file_path(
        output_folder,
        (
            original_file_name
            + "_col_"
            + column_clean
            + "_logs_"
            + model_choice_clean_short
            + ".json"
        ),
        allowed_root=OUTPUT_FOLDER,
    )

    with open(
        out_logged_content_df_path, "w", encoding="utf-8-sig", errors="replace"
    ) as f:
        f.write(json.dumps(out_logged_content))

    log_files_output_list_state.append(out_logged_content_df_path)
    log_files_output_after_sum.append(out_logged_content_df_path)

    # Map to the UI outputs list expected by the new single-call wiring
    # Use the original markdown with renamed columns if produce_structured_summary_radio is "Yes"
    final_display_markdown = (
        display_markdown_updated if display_markdown_updated else display_markdown
    )
    if produce_structures_summary_choice == "Yes" and not skip_post_extraction:
        final_display_markdown = unique_table_df_display_table_markdown

    return (
        final_display_markdown,
        out_topics_table,
        unique_df_after_dedup,
        ref_df_after_dedup,
        topic_extraction_output_files,
        text_output_file_list_state,
        out_latest_batch_completed,
        log_files_output_after_sum if log_files_output_after_sum else out_log_files,
        log_files_output_list_state,
        (
            conversation_metadata_text_updated
            if conversation_metadata_text_updated
            else out_conversation_metadata
        ),
        total_time_taken,
        out_file_paths_1,
        summarisation_input_files,
        out_gradio_df,
        list(),  # modification_input_files placeholder
        out_join_files,
        out_missing_df,
        total_input_tokens,
        total_output_tokens,
        total_number_of_calls,
        out_message,
        summary_reference_table_sample_state,
        summarised_references_markdown,
        master_unique_topics_df_revised_summaries_state,
        master_reference_df_revised_summaries_state,
        summary_output_files,
        summarised_outputs_list,
        latest_summary_completed_num,
        overall_summarisation_input_files,
        overall_summary_output_files,
        overall_summarised_output_markdown,
        summarised_output_df,
        out_logged_content,
    )


# When LLM deduplication button pressed, deduplicate data using LLM
def deduplicate_topics_llm_wrapper(
    reference_df,
    topic_summary_df,
    reference_table_file_name,
    unique_topics_table_file_name,
    model_choice,
    in_api_key,
    temperature,
    in_excel_sheets,
    merge_sentiment,
    merge_general_topics,
    in_data_files,
    chosen_cols,
    output_folder,
    candidate_topics=None,
    azure_endpoint="",
    api_url=None,
    aws_access_key_textbox="",
    aws_secret_key_textbox="",
    aws_region_textbox="",
    azure_api_key_textbox="",
    sentiment_checkbox="Negative or Positive",
):
    # Ensure custom model_choice is registered in model_name_map
    ensure_model_in_map(model_choice)
    model_source = model_name_map[model_choice]["source"]
    return deduplicate_topics_llm(
        reference_df,
        topic_summary_df,
        reference_table_file_name,
        unique_topics_table_file_name,
        model_choice,
        in_api_key,
        temperature,
        model_source,
        None,
        None,
        None,
        None,
        in_excel_sheets,
        merge_sentiment,
        merge_general_topics,
        in_data_files,
        chosen_cols,
        output_folder,
        candidate_topics,
        azure_endpoint,
        OUTPUT_DEBUG_FILES,
        api_url,
        aws_access_key_textbox,
        aws_secret_key_textbox,
        aws_region_textbox,
        azure_api_key_textbox,
        sentiment_checkbox=sentiment_checkbox,
    )


def _setup_improve_topic_names_clients(
    model_choice: str,
    model_source: str,
    in_api_key: str,
    temperature: float,
    system_prompt: str,
    aws_access_key_textbox: str,
    aws_secret_key_textbox: str,
    aws_region_textbox: str,
    azure_api_key_textbox: str,
    azure_endpoint: str,
    api_url: str | None,
    model_name_map_dict: dict,
):
    """Set up LLM clients for improve-topic-names calls (mirrors LLM dedupe setup)."""
    client = None
    config = None
    bedrock_runtime = None

    if "Gemini" in model_source:
        client, config = construct_gemini_generative_model(
            in_api_key,
            temperature,
            model_choice,
            system_prompt,
            max_tokens,
            LLM_SEED,
        )
    elif "Azure/OpenAI" in model_source:
        if azure_api_key_textbox:
            os.environ["AZURE_INFERENCE_CREDENTIAL"] = azure_api_key_textbox
        client, config = construct_azure_client(
            in_api_key=azure_api_key_textbox, endpoint=azure_endpoint
        )
    elif "AWS" in model_source:
        bedrock_runtime = connect_to_bedrock_runtime(
            model_name_map_dict,
            model_choice,
            aws_access_key_textbox,
            aws_secret_key_textbox,
            aws_region_textbox,
        )
    elif "Local" in model_source:
        pass
    elif "inference-server" in model_source:
        if api_url is None:
            raise ValueError(
                "api_url is required when model_source is 'inference-server'"
            )
    else:
        raise ValueError(f"Unsupported model source: {model_source}")

    return client, config, bedrock_runtime


def _parse_improve_topic_name_response(
    response_text: str,
    current_topic: str,
) -> tuple[str, str, str]:
    """Parse LLM markdown table into suggested General topic, Subtopic, and Rationale."""
    parsed_df, is_error = convert_response_text_to_dataframe(response_text)
    if is_error or parsed_df is None or parsed_df.empty:
        raise ValueError("Could not parse improve-topic-name markdown table from LLM.")

    general_col = _find_parsed_table_column(parsed_df, "Suggested General topic")
    if general_col is None:
        general_col = _find_parsed_table_column(parsed_df, "General topic")
    subtopic_col = _find_parsed_table_column(parsed_df, "Suggested Subtopic")
    if subtopic_col is None:
        subtopic_col = _find_parsed_table_column(parsed_df, "Subtopic")
    rationale_col = _find_parsed_table_column(parsed_df, "Rationale")

    if subtopic_col is None:
        raise ValueError(
            "LLM response missing 'Suggested Subtopic' column for topic rename."
        )

    row = parsed_df.iloc[0]
    suggested_general = (
        normalize_topic_name_for_llm(row.get(general_col, "")) if general_col else ""
    )
    suggested_subtopic = normalize_topic_name_for_llm(row.get(subtopic_col, ""))
    rationale = str(row.get(rationale_col, "") or "").strip() if rationale_col else ""

    if not suggested_subtopic:
        suggested_subtopic = normalize_topic_name_for_llm(current_topic)

    return suggested_general, suggested_subtopic, rationale


def suggest_improved_topic_names(
    pivot_file,
    selected_topics: List[str],
    model_choice: str,
    in_api_key: str = "",
    temperature: float = 0.6,
    sample_size: int = 12,
    random_seed: int = LLM_SEED,
    context_textbox: str = "",
    aws_access_key_textbox: str = "",
    aws_secret_key_textbox: str = "",
    aws_region_textbox: str = "",
    azure_api_key_textbox: str = "",
    azure_endpoint_textbox: str = "",
    api_url: str = None,
    output_folder: str = OUTPUT_FOLDER,
    model_name_map_dict: dict = model_name_map,
    local_model=None,
    tokenizer=None,
    progress=Progress(track_tqdm=True),
) -> Tuple[pd.DataFrame, str, int, int, int, float]:
    """
    Suggest clearer General topic / Subtopic names for selected pivot-table topics.

    For each selected topic, samples assigned responses and asks the LLM for a
    descriptive rename. Returns a review dataframe for accept/reject in the UI.
    """
    ensure_model_in_map(model_choice, model_name_map_dict)
    model_source = model_name_map_dict[model_choice]["source"]

    file_path = resolve_uploaded_file_path(pivot_file)
    pivot_df, topic_columns, response_col, id_col = load_topic_response_pivot(file_path)

    if not selected_topics:
        raise ValueError("Select at least one topic to rename.")

    missing = [t for t in selected_topics if t not in topic_columns]
    if missing:
        raise ValueError(
            "Selected topics not found in pivot table: " + ", ".join(missing[:5])
        )

    try:
        sample_size = int(sample_size)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"sample_size must be an integer, got {sample_size!r}"
        ) from exc
    if sample_size < 1:
        raise ValueError("sample_size must be at least 1.")

    consultation_context = ""
    if context_textbox and str(context_textbox).strip():
        consultation_context = str(context_textbox).strip()

    system_prompt = improve_topic_names_system_prompt.format(
        column_name=resolve_column_name(response_col),
        consultation_context=consultation_context,
    )

    client, config, bedrock_runtime = _setup_improve_topic_names_clients(
        model_choice=model_choice,
        model_source=model_source,
        in_api_key=in_api_key,
        temperature=temperature,
        system_prompt=system_prompt,
        aws_access_key_textbox=aws_access_key_textbox,
        aws_secret_key_textbox=aws_secret_key_textbox,
        aws_region_textbox=aws_region_textbox,
        azure_api_key_textbox=azure_api_key_textbox,
        azure_endpoint=azure_endpoint_textbox,
        api_url=api_url,
        model_name_map_dict=model_name_map_dict,
    )

    review_rows = []
    whole_conversation_metadata: list[str] = []
    number_of_calls = 0
    skipped: list[str] = []
    tic = time.perf_counter()

    for topic_name in tqdm(
        selected_topics, desc="Improving topic names", total=len(selected_topics)
    ):
        sample_df, assigned_count = sample_responses_for_topic(
            pivot_df=pivot_df,
            topic_column=topic_name,
            response_column=response_col,
            sample_size=sample_size,
            random_seed=int(random_seed),
            id_column=id_col,
            max_response_chars=min(1500, max_comment_character_length),
        )
        if sample_df.empty:
            skipped.append(topic_name)
            review_rows.append(
                {
                    "Current topic": topic_name,
                    "Suggested General topic": "",
                    "Suggested Subtopic": topic_name,
                    "Rationale": "No assigned responses found for this topic.",
                    "Sample size": 0,
                    "Accept": "No",
                }
            )
            continue

        response_table = sample_df[["Response ID", "Response"]].to_markdown(index=False)
        formatted_prompt = improve_topic_names_prompt.format(
            current_topic_name=topic_name,
            response_table=response_table,
        )

        conversation_history: list = []
        whole_conversation: list = []
        topic_metadata: list = []

        (
            _responses,
            conversation_history,
            whole_conversation,
            topic_metadata,
            response_text,
            _guardrail_intervened,
        ) = call_llm_with_markdown_table_checks(
            batch_prompts=[formatted_prompt],
            system_prompt=system_prompt,
            conversation_history=conversation_history,
            whole_conversation=whole_conversation,
            whole_conversation_metadata=topic_metadata,
            client=client,
            client_config=config,
            model_choice=model_choice,
            temperature=temperature,
            reported_batch_no=number_of_calls + 1,
            local_model=local_model,
            tokenizer=tokenizer,
            bedrock_runtime=bedrock_runtime,
            model_source=model_source,
            MAX_OUTPUT_VALIDATION_ATTEMPTS=3,
            assistant_prefill=improve_topic_names_assistant_prefill,
            master=False,
            CHOSEN_LOCAL_MODEL_TYPE=CHOSEN_LOCAL_MODEL_TYPE,
            random_seed=int(random_seed),
            api_url=api_url,
        )
        number_of_calls += 1
        whole_conversation_metadata.extend(topic_metadata)

        try:
            suggested_general, suggested_subtopic, rationale = (
                _parse_improve_topic_name_response(response_text, topic_name)
            )
            accept_value = "Yes"
        except Exception as e:
            print(f"Failed to parse rename suggestion for '{topic_name}': {e}")
            suggested_general = ""
            suggested_subtopic = topic_name
            rationale = f"Could not parse LLM suggestion ({e})."
            accept_value = "No"

        review_rows.append(
            {
                "Current topic": topic_name,
                "Suggested General topic": suggested_general,
                "Suggested Subtopic": suggested_subtopic,
                "Rationale": rationale,
                "Sample size": len(sample_df),
                "Accept": accept_value,
            }
        )

    review_df = pd.DataFrame(review_rows)
    if review_df.empty:
        review_df = pd.DataFrame(
            columns=[
                "Current topic",
                "Suggested General topic",
                "Suggested Subtopic",
                "Rationale",
                "Sample size",
                "Accept",
            ]
        )

    total_input_tokens = 0
    total_output_tokens = 0
    for metadata in whole_conversation_metadata:
        if not isinstance(metadata, str):
            continue
        if "input_tokens:" in metadata and "output_tokens:" in metadata:
            try:
                total_input_tokens += int(
                    metadata.split("input_tokens: ")[1].split(" ")[0]
                )
                total_output_tokens += int(
                    metadata.split("output_tokens: ")[1].split(" ")[0]
                )
            except (IndexError, ValueError):
                pass

    elapsed = time.perf_counter() - tic
    message = (
        f"Suggested improved names for {len(selected_topics) - len(skipped)} of "
        f"{len(selected_topics)} selected topics "
        f"({number_of_calls} LLM calls, {elapsed:.1f}s)."
    )
    if skipped:
        message += (
            f" Skipped {len(skipped)} topic(s) with no assigned responses: "
            + ", ".join(skipped[:5])
            + ("..." if len(skipped) > 5 else "")
            + "."
        )
    message += (
        " Review the table, set Accept to Yes/No, then save the suggested topics CSV."
    )

    # Ensure output root exists; reject client-supplied paths outside OUTPUT_FOLDER.
    ensure_safe_output_folder(output_folder, allowed_root=OUTPUT_FOLDER)

    return (
        review_df,
        message,
        total_input_tokens,
        total_output_tokens,
        number_of_calls,
        elapsed,
    )


@spaces.GPU(duration=MAX_SPACES_GPU_RUN_TIME)
def suggest_improved_topic_names_wrapper(
    pivot_file,
    selected_topics: List[str],
    model_choice: str,
    in_api_key: str = "",
    temperature: float = 0.6,
    sample_size: int = 12,
    random_seed: int = LLM_SEED,
    context_textbox: str = "",
    aws_access_key_textbox: str = "",
    aws_secret_key_textbox: str = "",
    aws_region_textbox: str = "",
    azure_api_key_textbox: str = "",
    azure_endpoint_textbox: str = "",
    api_url: str = None,
    output_folder: str = OUTPUT_FOLDER,
    progress=Progress(track_tqdm=True),
) -> Tuple[pd.DataFrame, str, int, int, int, float]:
    """Gradio wrapper for suggest_improved_topic_names."""
    return suggest_improved_topic_names(
        pivot_file=pivot_file,
        selected_topics=selected_topics,
        model_choice=model_choice,
        in_api_key=in_api_key,
        temperature=temperature,
        sample_size=sample_size,
        random_seed=random_seed,
        context_textbox=context_textbox,
        aws_access_key_textbox=aws_access_key_textbox,
        aws_secret_key_textbox=aws_secret_key_textbox,
        aws_region_textbox=aws_region_textbox,
        azure_api_key_textbox=azure_api_key_textbox,
        azure_endpoint_textbox=azure_endpoint_textbox,
        api_url=api_url,
        output_folder=output_folder,
        progress=progress,
    )


def load_pivot_topics_for_ui(pivot_file):
    """Load pivot upload and return topic CheckboxGroup update plus status message."""
    if pivot_file is None:
        return (
            gr.CheckboxGroup(choices=[], value=[]),
            [],
            "Upload a Topic response pivot table (xlsx or csv).",
        )
    try:
        file_path = resolve_uploaded_file_path(pivot_file)
        pivot_df, topic_columns, _response_col, _id_col = load_topic_response_pivot(
            file_path
        )
        message = (
            f"Loaded pivot with {len(pivot_df)} responses and "
            f"{len(topic_columns)} topics. Select topics to rename."
        )
        return (
            gr.CheckboxGroup(choices=topic_columns, value=topic_columns),
            topic_columns,
            message,
        )
    except Exception as e:
        return (
            gr.CheckboxGroup(choices=[], value=[]),
            [],
            f"Could not load pivot table: {e}",
        )


def select_all_improve_topics(topic_list):
    """Select all topics currently available in the CheckboxGroup."""
    if not topic_list:
        return []
    return list(topic_list)


def clear_all_improve_topics():
    """Clear topic selection."""
    return []


def set_all_improve_accept(review_df: pd.DataFrame, accept_value: str = "Yes"):
    """Set Accept column for all review rows."""
    empty_cols = [
        "Current topic",
        "Suggested General topic",
        "Suggested Subtopic",
        "Rationale",
        "Sample size",
        "Accept",
    ]
    if review_df is None or (isinstance(review_df, pd.DataFrame) and review_df.empty):
        return pd.DataFrame(columns=empty_cols)
    df = review_df.copy()
    df["Accept"] = accept_value
    return df


def save_improved_topics_csv(
    review_df: pd.DataFrame,
    pivot_file=None,
    output_folder: str = OUTPUT_FOLDER,
) -> Tuple[str | None, str]:
    """Save accepted/rejected review rows as a suggested-topics CSV."""
    if review_df is None or (isinstance(review_df, pd.DataFrame) and review_df.empty):
        return None, "No review table to save. Suggest topic names first."

    base_name = "improved_topics"
    if pivot_file is not None:
        try:
            file_path = resolve_uploaded_file_path(pivot_file)
            base_name = clean_column_name(
                get_file_name_no_ext(file_path), max_length=30, front_characters=True
            )
        except Exception:
            pass

    try:
        # Harden against client-controlled Gradio output_folder_state path traversal.
        output_path = safe_output_file_path(
            output_folder,
            f"{base_name}_improved_suggested_topics.csv",
            allowed_root=OUTPUT_FOLDER,
        )
    except ValueError as exc:
        return None, f"Refused to save outside allowed output folder: {exc}"

    written = write_improved_topics_csv(review_df, output_path)
    if not written:
        return None, "No topics to write. Check Accept / Suggested Subtopic values."
    return written, f"Saved suggested topics CSV: {written}"
