"""Every user-facing string lives here (English default, optional French).

No global state: the active language is passed around explicitly.  ``t()``
falls back to the English string, then to the key itself, so a missing
translation can never break a run.
"""

from __future__ import annotations

from typing import Any

SUPPORTED_LANGUAGES = ("en", "fr")

_STRINGS: dict[str, dict[str, str]] = {
    "en": {
        # ----- errors -------------------------------------------------------
        "err_file_not_found": "File not found: {path}",
        "err_empty_file": "Empty file: {path}",
        "err_header_only": "Header-only file (no data rows): {path}",
        "err_duplicate_columns": "Duplicate column names are not supported: {names}",
        "err_no_issues": "No issues were detected; there is nothing to plan.",
        "err_no_plan": "No plan exists yet. Call analyze() then interactive()/auto() first.",
        "err_approval_required": (
            "Steps are not approved. Re-run interactive()/auto(approve=True) or call "
            "clean(approve=True) to approve the current plan explicitly."
        ),
        "err_overwrite_refused": (
            "Refusing to overwrite '{path}'. Pass overwrite=True to confirm."
        ),
        "err_step_failed": "Step {index} ({strategy} on '{column}') failed: {error}",
        "err_invalid_input_type": "Expected a path (str/pathlib) or a pandas DataFrame, got {type}.",
        "err_no_dropped": "No rows have been dropped yet (run clean() first).",
        "err_plan_missing_columns": "Plan references missing columns: {columns}",
        "err_schema_incompatible": "Strict mode: the schema is incompatible with this plan: {details}",
        "err_plan_new_issues": "New issues not covered by this plan: {issues}",
        "err_plan_column_count": (
            "Plan was built for {expected} columns but the data has {actual}."
        ),
        "err_not_approved": "Step {index} is not approved; nothing was executed.",
        "err_destructive_unflagged": (
            "Step {index} ({strategy} on '{column}') is destructive but not flagged as "
            "such; refusing to execute it."
        ),
        "err_unsupported_strategy": "Unsupported strategy: {strategy}",
        "err_invalid_policy": "Unknown policy '{policy}' (use 'conservative').",
        "err_invalid_language": "Unknown language '{language}' (use 'en' or 'fr').",
        "err_empty_frame": "The DataFrame has no columns or no rows.",
        "err_unknown_issue": "Unknown issue kind: {kind}",
        "err_bad_answers": "answers must be a dict or a callable(question) -> answer.",
        "err_duplicate_key_columns": "Key columns are not present in the data: {columns}",
        "err_no_source": "This plan was not generated from a file path; provide a DataFrame to apply_plan().",
        # ----- questions -----------------------------------------------------
        "q_header": "Column '{column}' | {kind} | affected: {count} ({pct:.1%})",
        "q_examples": "  Examples: {examples}",
        "q_recommended": "  Recommended: {label} — {reason}",
        "q_skip": "skip (leave unchanged)",
        "q_prompt": "  Your choice [{default}]: ",
        "q_invalid": "  Invalid choice '{value}'. Valid options: {options}.",
        "q_retries": "  Too many invalid answers ({n}); skipping this issue safely.",
        "q_interrupt": (
            "Interrupted. The original data is untouched and the plan so far is kept."
        ),
        "q_group_prompt": (
            "  Apply '{label}' to all {n} text columns with the same issue? [Y/n]: "
        ),
        "q_defaults_prompt": "Accept all recommended SAFE defaults? [Y/n]: ",
        "q_defaults_yes": "Yes, apply safe defaults",
        "q_defaults_no": "No, ask me question by question",
        "q_confirm_destructive": (
            "  DESTRUCTIVE: {detail}. Confirm? [y/N]: "
        ),
        "q_custom_value_prompt": "  Canonical value to use: ",
        "q_indicator_prompt": (
            "  Add an indicator column for every imputed value, so nothing is silently "
            "invented? [y/N]: "
        ),
        "q_done": "Plan built: {n} step(s), {d} destructive step(s).",
        "q_all_safe": "All proposed steps are non-destructive.",
        # ----- issue labels --------------------------------------------------
        "kind_missing": "missing values",
        "kind_disguised_missing": "disguised missing tokens",
        "kind_whitespace": "whitespace inconsistencies",
        "kind_text_variants": "text variants (case/accent/space)",
        "kind_numeric_as_text": "numbers stored as text",
        "kind_mixed_types": "mixed value types",
        "kind_constant": "constant column",
        "kind_id_like": "ID-like column",
        "kind_exact_duplicates": "exact duplicate rows",
        "kind_key_duplicates": "duplicates on key {keys}",
        "kind_mostly_missing": "mostly empty column",
        # ----- option labels -------------------------------------------------
        "opt_leave": "leave unchanged",
        "opt_skip": "skip (leave unchanged)",
        "opt_strip": "strip leading/trailing whitespace",
        "opt_strip_collapse": "strip and collapse internal whitespace",
        "opt_convert": "convert disguised tokens to missing values",
        "opt_canonical": "merge variants into '{value}'",
        "opt_custom": "choose another canonical value",
        "opt_median": "impute with median",
        "opt_mean": "impute with mean",
        "opt_mode": "impute with most frequent value",
        "opt_constant": "impute with constant '{value}'",
        "opt_drop_rows": "drop rows with a missing value (destructive)",
        "opt_remove_first": "remove duplicates, keep first (destructive)",
        "opt_remove_last": "remove duplicates, keep last (destructive)",
        "opt_review": "leave for manual review",
        "opt_convert_int": "convert to nullable integer",
        "opt_convert_float": "convert to nullable decimal number",
        "opt_to_string": "convert all values to text",
        "opt_add_indicator": "also add an indicator column '{value}'",
        # ----- recommendation reasons ---------------------------------------
        "reason_numeric_low_skew": "numeric column, distribution is roughly symmetric",
        "reason_numeric_high_skew": "numeric column, strongly skewed: median resists outliers",
        "reason_categorical_low": "few missing values in a categorical column: keep original information",
        "reason_categorical_mid": "categorical column: an explicit 'Unknown' keeps the rows and the information",
        "reason_mostly_missing": "more than 40% missing: imputing would invent most of the column",
        "reason_id_like": "identifier columns must never be imputed or converted",
        "reason_whitespace": "safe, reversible formatting fix; enables reliable comparisons",
        "reason_disguised": "makes hidden missing values visible without deleting anything",
        "reason_duplicates": "identical rows are redundant; keeping the first is the usual convention",
        "reason_key_dup_review": "same key can legitimately appear twice; review before deleting",
        "reason_numeric_text": "values look numeric; conversion is needed before arithmetic",
        "reason_leading_zeros": "leading zeros suggest an identifier: do not convert",
        "reason_mixed": "mixed types: text conversion is the only lossless common type",
        "reason_constant": "a single value carries no variation; left as-is by default",
        "reason_variants": "most frequent spelling is a reasonable canonical value",
        "reason_safe_default": "non-destructive rule-based default",
        "reason_manual": "chosen by the analyst",
        # ----- warnings ------------------------------------------------------
        "warn_skew": "Strongly skewed numeric column: median chosen over mean to resist outliers.",
        "warn_mostly_missing": "Column '{column}' is {pct:.1%} missing: imputation is not proposed.",
        "warn_destructive": "Destructive step on '{column}': {detail}",
        "warn_new_issues": "New issues not covered by the saved plan: {issues}",
        "warn_missing_columns": "Columns missing from the new file: {columns}",
        "warn_extra_columns": "New columns in the file (plan ignores them): {columns}",
        "warn_type_conversion_skipped": (
            "Column '{column}' was not converted; numeric imputation was downgraded to 'leave'."
        ),
        "warn_source_changed": (
            "Source file content changed since this plan was created: {path}. "
            "Schema compatibility is checked separately; continuing is safe for a data refresh."
        ),
        "warn_rows_changed": (
            "Row count changed since the plan was created ({expected} -> {actual}); "
            "expected for a refresh, but review the preview."
        ),
        "warn_schema_changed": (
            "The schema (columns or dtypes) differs from the plan's schema signature."
        ),
        "warn_column_changed": (
            "Column '{column}' significantly changed since the plan was created ({detail}); "
            "its step may do nothing or fail."
        ),
        "warn_no_variants": "No case/accent-only variants found in '{column}'.",
        "warn_replay_changes": "Plan replay: {n} row(s) would be dropped.",
        # ----- report --------------------------------------------------------
        "rep_title": "GERSNIS Tiny Analyst — cleaning report",
        "rep_general": "General",
        "rep_source": "Source",
        "rep_rows": "Rows before / after",
        "rep_cols": "Columns before / after",
        "rep_encoding": "Encoding detected",
        "rep_sep": "Delimiter detected",
        "rep_decimal": "Decimal separator",
        "rep_timestamp": "Generated at",
        "rep_version": "Library version",
        "rep_per_column": "Missing values per column (before -> after)",
        "rep_disguised": "Disguised-missing tokens converted",
        "rep_duplicates_removed": "Duplicate rows removed",
        "rep_text_norm": "Text values normalized",
        "rep_ops": "Operations",
        "rep_applied": "Applied",
        "rep_skipped": "Skipped",
        "rep_dropped": "Rows dropped by reason",
        "rep_warnings": "Warnings",
        "rep_none": "none",
        "rep_before": "before",
        "rep_after": "after",
        "rep_reason": "reason",
        "rep_step": "Step",
        "rep_column": "column",
        "rep_strategy": "strategy",
        "rep_affected": "affected rows",
        "rep_destructive": "destructive",
        "rep_approved": "approved",
        "rep_step_skipped": "skipped: {reason}",
        "rep_no_ops": "No operations applied.",
        # ----- preview -------------------------------------------------------
        "prev_title": "Preview (no data has been modified)",
        "prev_no_steps": "The plan contains no steps.",
        "prev_affected": "Affected rows: {n}",
        "prev_before_after": "Example: {column}: {before!r} -> {after!r}",
        "prev_dropped": "Rows that would be dropped: {n} ({pct:.1%})",
        "prev_warnings": "Warnings: {items}",
        "prev_destructive": "DESTRUCTIVE",
        "prev_safe": "safe",
        # ----- loaders -------------------------------------------------------
        "load_detect": "Detected encoding={encoding}, delimiter={sep!r}, decimal={decimal!r}",
        # ----- CLI -----------------------------------------------------------
        "cli_desc": "Deterministic, human-in-the-loop CSV cleaning (v0.1).",
        "cli_analyze": "Profile a CSV and print detected issues.",
        "cli_clean": "Build a conservative plan, preview it, and clean on approval.",
        "cli_out": "Output CSV path.",
        "cli_plan": "Saved plan JSON to replay (or to write when provided with --save-plan).",
        "cli_yes": "Approve the conservative plan without interactive prompts.",
        "cli_saved": "Cleaned data written to {path}",
        "cli_saved_plan": "Plan written to {path}",
    },
    "fr": {
        # ----- errors -------------------------------------------------------
        "err_file_not_found": "Fichier introuvable : {path}",
        "err_empty_file": "Fichier vide : {path}",
        "err_header_only": "Fichier contenant uniquement l'en-tête : {path}",
        "err_duplicate_columns": "Noms de colonnes dupliqués non pris en charge : {names}",
        "err_no_issues": "Aucun problème détecté ; aucun plan à établir.",
        "err_no_plan": (
            "Aucun plan n'existe encore. Appelez d'abord analyze() puis interactive()/auto()."
        ),
        "err_approval_required": (
            "Les étapes ne sont pas approuvées. Relancez interactive()/auto(approve=True) "
            "ou appelez clean(approve=True) pour approuver explicitement le plan actuel."
        ),
        "err_overwrite_refused": (
            "Refus d'écraser '{path}'. Passez overwrite=True pour confirmer."
        ),
        "err_step_failed": "Étape {index} ({strategy} sur '{column}') échouée : {error}",
        "err_invalid_input_type": (
            "Attendu un chemin (str/pathlib) ou un DataFrame pandas, reçu {type}."
        ),
        "err_no_dropped": "Aucune ligne supprimée (exécutez d'abord clean()).",
        "err_plan_missing_columns": "Colonnes absentes du plan : {columns}",
        "err_schema_incompatible": "Mode strict : le schéma est incompatible avec ce plan : {details}",
        "err_plan_new_issues": "Nouveaux problèmes non couverts par ce plan : {issues}",
        "err_plan_column_count": (
            "Le plan a été construit pour {expected} colonnes mais les données en ont {actual}."
        ),
        "err_not_approved": "L'étape {index} n'est pas approuvée ; rien n'a été exécuté.",
        "err_destructive_unflagged": (
            "L'étape {index} ({strategy} sur '{column}') est destructive mais n'est pas "
            "marquée comme telle ; exécution refusée."
        ),
        "err_unsupported_strategy": "Stratégie non prise en charge : {strategy}",
        "err_invalid_policy": "Politique inconnue '{policy}' (utilisez 'conservative').",
        "err_invalid_language": "Langue inconnue '{language}' (utilisez 'en' ou 'fr').",
        "err_empty_frame": "Le DataFrame n'a ni colonnes ni lignes.",
        "err_unknown_issue": "Type de problème inconnu : {kind}",
        "err_bad_answers": "answers doit être un dict ou callable(question) -> réponse.",
        "err_duplicate_key_columns": "Colonnes clés absentes des données : {columns}",
        "err_no_source": (
            "Ce plan ne provient pas d'un chemin de fichier ; fournissez un DataFrame à apply_plan()."
        ),
        # ----- questions -----------------------------------------------------
        "q_header": "Colonne '{column}' | {kind} | concernées : {count} ({pct:.1%})",
        "q_examples": "  Exemples : {examples}",
        "q_recommended": "  Recommandé : {label} — {reason}",
        "q_skip": "passer (ne rien changer)",
        "q_prompt": "  Votre choix [{default}] : ",
        "q_invalid": "  Choix invalide '{value}'. Options valides : {options}.",
        "q_retries": "  Trop de réponses invalides ({n}) ; ce problème est passé sans risque.",
        "q_interrupt": (
            "Interrompu. Les données d'origine sont intactes et le plan en cours est conservé."
        ),
        "q_group_prompt": (
            "  Appliquer « {label} » aux {n} colonnes textuelles ayant le même problème ? [O/n] : "
        ),
        "q_defaults_prompt": "Accepter tous les réglages sûrs recommandés ? [O/n] : ",
        "q_defaults_yes": "Oui, appliquer les réglages sûrs",
        "q_defaults_no": "Non, poser les questions une par une",
        "q_confirm_destructive": (
            "  DESTRUCTIF : {detail}. Confirmer ? [o/N] : "
        ),
        "q_custom_value_prompt": "  Valeur canonique à utiliser : ",
        "q_indicator_prompt": (
            "  Ajouter une colonne indicatrice pour chaque valeur imputée, afin que rien "
            "ne soit inventé silencieusement ? [o/N] : "
        ),
        "q_done": "Plan construit : {n} étape(s), {d} étape(s) destructive(s).",
        "q_all_safe": "Toutes les étapes proposées sont non destructives.",
        # ----- issue labels --------------------------------------------------
        "kind_missing": "valeurs manquantes",
        "kind_disguised_missing": "valeurs manquantes déguisées",
        "kind_whitespace": "incohérences d'espaces",
        "kind_text_variants": "variantes de texte (casse/accents/espaces)",
        "kind_numeric_as_text": "nombres stockés en texte",
        "kind_mixed_types": "types de valeurs mixtes",
        "kind_constant": "colonne constante",
        "kind_id_like": "colonne de type identifiant",
        "kind_exact_duplicates": "lignes dupliquées exactes",
        "kind_key_duplicates": "doublons sur la clé {keys}",
        "kind_mostly_missing": "colonne presque vide",
        # ----- option labels -------------------------------------------------
        "opt_leave": "ne rien changer",
        "opt_skip": "passer (ne rien changer)",
        "opt_strip": "supprimer les espaces en début/fin",
        "opt_strip_collapse": "supprimer et réduire les espaces internes",
        "opt_convert": "convertir les jetons en valeurs manquantes",
        "opt_canonical": "fusionner les variantes vers « {value} »",
        "opt_custom": "choisir une autre valeur canonique",
        "opt_median": "imputer par la médiane",
        "opt_mean": "imputer par la moyenne",
        "opt_mode": "imputer par la valeur la plus fréquente",
        "opt_constant": "imputer par la constante « {value} »",
        "opt_drop_rows": "supprimer les lignes à valeur manquante (destructif)",
        "opt_remove_first": "supprimer les doublons, garder le premier (destructif)",
        "opt_remove_last": "supprimer les doublons, garder le dernier (destructif)",
        "opt_review": "laisser à une revue manuelle",
        "opt_convert_int": "convertir en entier nullable",
        "opt_convert_float": "convertir en nombre décimal nullable",
        "opt_to_string": "convertir toutes les valeurs en texte",
        "opt_add_indicator": "ajouter aussi une colonne indicatrice « {value} »",
        # ----- recommendation reasons ---------------------------------------
        "reason_numeric_low_skew": "colonne numérique, distribution à peu près symétrique",
        "reason_numeric_high_skew": "colonne numérique très asymétrique : la médiane résiste aux extrêmes",
        "reason_categorical_low": "peu de valeurs manquantes dans une colonne catégorielle : conserver l'information",
        "reason_categorical_mid": "colonne catégorielle : un « Unknown » explicite garde les lignes et l'information",
        "reason_mostly_missing": "plus de 40 % de valeurs manquantes : imputer inventerait l'essentiel de la colonne",
        "reason_id_like": "les identifiants ne doivent jamais être imputés ni convertis",
        "reason_whitespace": "correction de format sûre et réversible ; rend les comparaisons fiables",
        "reason_disguised": "rend visibles les valeurs manquantes cachées sans rien supprimer",
        "reason_duplicates": "les lignes identiques sont redondantes ; garder la première est l'usage",
        "reason_key_dup_review": "une même clé peut légitimement apparaître deux fois ; à vérifier",
        "reason_numeric_text": "les valeurs semblent numériques ; une conversion est nécessaire avant calcul",
        "reason_leading_zeros": "les zéros initiaux suggèrent un identifiant : ne pas convertir",
        "reason_mixed": "types mixtes : le texte est le seul type commun sans perte",
        "reason_constant": "une seule valeur n'apporte aucune variation ; laissée telle quelle",
        "reason_variants": "l'orthographe la plus fréquente est une valeur canonique raisonnable",
        "reason_safe_default": "réglage par défaut sûr, basé sur des règles",
        "reason_manual": "choisi par l'analyste",
        # ----- warnings ------------------------------------------------------
        "warn_skew": "Colonne numérique très asymétrique : la médiane est préférée à la moyenne.",
        "warn_mostly_missing": "La colonne '{column}' est manquante à {pct:.1%} : aucune imputation n'est proposée.",
        "warn_destructive": "Étape destructive sur '{column}' : {detail}",
        "warn_new_issues": "Nouveaux problèmes non couverts par le plan enregistré : {issues}",
        "warn_missing_columns": "Colonnes absentes du nouveau fichier : {columns}",
        "warn_extra_columns": "Nouvelles colonnes dans le fichier (ignorées par le plan) : {columns}",
        "warn_type_conversion_skipped": (
            "La colonne '{column}' n'a pas été convertie ; l'imputation numérique est remplacée par « ne rien changer »."
        ),
        "warn_source_changed": (
            "Le contenu du fichier source a changé depuis la création de ce plan : {path}. "
            "La compatibilité du schéma est vérifiée séparément ; continuer est sûr pour un rafraîchissement."
        ),
        "warn_rows_changed": (
            "Le nombre de lignes a changé depuis la création du plan ({expected} -> {actual}) ; "
            "attendu pour un rafraîchissement, mais vérifiez l'aperçu."
        ),
        "warn_schema_changed": (
            "Le schéma (colonnes ou types) diffère de la signature de schéma du plan."
        ),
        "warn_column_changed": (
            "La colonne '{column}' a significativement changé depuis la création du plan ({detail}) ; "
            "son étape peut ne rien faire ou échouer."
        ),
        "warn_no_variants": "Aucune variante différant seulement par la casse/les accents dans '{column}'.",
        "warn_replay_changes": "Rejeu du plan : {n} ligne(s) seraient supprimées.",
        # ----- report --------------------------------------------------------
        "rep_title": "GERSNIS Tiny Analyst — rapport de nettoyage",
        "rep_general": "Général",
        "rep_source": "Source",
        "rep_rows": "Lignes avant / après",
        "rep_cols": "Colonnes avant / après",
        "rep_encoding": "Encodage détecté",
        "rep_sep": "Séparateur détecté",
        "rep_decimal": "Séparateur décimal",
        "rep_timestamp": "Généré le",
        "rep_version": "Version de la bibliothèque",
        "rep_per_column": "Valeurs manquantes par colonne (avant -> après)",
        "rep_disguised": "Jetons déguisés convertis",
        "rep_duplicates_removed": "Lignes dupliquées supprimées",
        "rep_text_norm": "Valeurs textuelles normalisées",
        "rep_ops": "Opérations",
        "rep_applied": "Appliquées",
        "rep_skipped": "Ignorées",
        "rep_dropped": "Lignes supprimées par motif",
        "rep_warnings": "Avertissements",
        "rep_none": "aucune",
        "rep_before": "avant",
        "rep_after": "après",
        "rep_reason": "motif",
        "rep_step": "Étape",
        "rep_column": "colonne",
        "rep_strategy": "stratégie",
        "rep_affected": "lignes concernées",
        "rep_destructive": "destructif",
        "rep_approved": "approuvé",
        "rep_step_skipped": "ignorée : {reason}",
        "rep_no_ops": "Aucune opération appliquée.",
        # ----- preview -------------------------------------------------------
        "prev_title": "Aperçu (aucune donnée n'a été modifiée)",
        "prev_no_steps": "Le plan ne contient aucune étape.",
        "prev_affected": "Lignes concernées : {n}",
        "prev_before_after": "Exemple : {column} : {before!r} -> {after!r}",
        "prev_dropped": "Lignes qui seraient supprimées : {n} ({pct:.1%})",
        "prev_warnings": "Avertissements : {items}",
        "prev_destructive": "DESTRUCTIF",
        "prev_safe": "sûr",
        # ----- loaders -------------------------------------------------------
        "load_detect": "Encodage détecté={encoding}, séparateur={sep!r}, décimal={decimal!r}",
        # ----- CLI -----------------------------------------------------------
        "cli_desc": "Nettoyage CSV déterministe et supervisé (v0.1).",
        "cli_analyze": "Profiler un CSV et afficher les problèmes détectés.",
        "cli_clean": "Construire un plan conservateur, le prévisualiser et nettoyer après approbation.",
        "cli_out": "Chemin du CSV de sortie.",
        "cli_plan": "Plan JSON enregistré à rejouer.",
        "cli_yes": "Approuver le plan conservateur sans invites interactives.",
        "cli_saved": "Données nettoyées écrites dans {path}",
        "cli_saved_plan": "Plan écrit dans {path}",
    },
}


def t(key: str, lang: str = "en", **kwargs: Any) -> str:
    """Return the translated, formatted string for ``key``.

    Missing keys in ``fr`` fall back to English, and missing keys entirely fall
    back to the key name.  Unknown language codes fall back to English.
    """
    table = _STRINGS.get(lang, _STRINGS["en"])
    text = table.get(key, _STRINGS["en"].get(key, key))
    if kwargs:
        try:
            return text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return text
    return text
