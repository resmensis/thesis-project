from __future__ import annotations
from pathlib import Path
import pandas as pd

from config import (
    CacheConfig,
    DataFilesConfig,
    RunControlConfig,
    DataRegimeConfig,
    HyperGridConfig,
    ReproducibilityConfig,
    CharacteristicsFrequency,
    LoggingConfig,
    WindowConfig,
    ModelSelectionConfig,
    EvaluationConfig,
)

from io_utils import ensure_dir, save_parquet, set_global_seed, setup_project_logger, maybe_load_parquet, save_pickle, maybe_load_pickle, has_expected_prediction_files
from dataset_builder import build_complete_dataset
from features import build_feature_panel
from prediction_window import run_pred_window
from evaluation import evaluate_predictions, create_evaulation_dataset, build_sp500_portfolio
from visualization import  r2_metrics



for x in ["A", "B"]:
    if x == "A":
        repro_cfg = ReproducibilityConfig(random_state=42)
        cache_cfg = CacheConfig(force_rebuild_feature_set=False, force_rebuild_dataset=False)
        data_cfg = DataFilesConfig()
        run_ctrl_cfg = RunControlConfig(feature_panel_only=False, load_predictions=True) 
        regime_cfg = DataRegimeConfig(mode="full", include_industry_dummies=False, include_macro_interactions=False, use_all_macros=True, ols3_only_mode=False)
        grid_cfg = HyperGridConfig()
        freq_cfg = CharacteristicsFrequency()
        log_cfg = LoggingConfig()
        window_cfg = WindowConfig(window_type="expanding")
        model_cfg = ModelSelectionConfig(run_all_models = True,
                                            models_to_run= []
                                        )
        eval_cfg = EvaluationConfig()

    if x == "B":
        repro_cfg = ReproducibilityConfig(random_state=42)
        cache_cfg = CacheConfig(force_rebuild_feature_set=False, force_rebuild_dataset=False)
        data_cfg = DataFilesConfig()
        run_ctrl_cfg = RunControlConfig(feature_panel_only=False, load_predictions=True) 
        regime_cfg = DataRegimeConfig(mode="full", include_industry_dummies=False, include_macro_interactions=False, use_all_macros=True, ols3_only_mode=False)
        grid_cfg = HyperGridConfig(use_extended_grids=True)
        freq_cfg = CharacteristicsFrequency()
        log_cfg = LoggingConfig()
        window_cfg = WindowConfig(window_type="expanding")
        model_cfg = ModelSelectionConfig(run_all_models = False,
                                        models_to_run= ["MLP"]
                                        )
        eval_cfg = EvaluationConfig()

    # ------------------------------------------------------------------
    # 0. Paths
    # ------------------------------------------------------------------
    complete_dataset_path=f"{cache_cfg.cache_dir}/complete_dataset.parquet"
    fama_french_charas_path=f"{cache_cfg.cache_dir}/fama_french_charas.parquet"
    descriptives_path=cache_cfg.descriptives_dir

    industry_suffix = "wDummies" if regime_cfg.include_industry_dummies else "noDummies"

    if not regime_cfg.include_macro_interactions:
        macro_suffix = "noInter"
    elif regime_cfg.use_all_macros:
        macro_suffix = "allInter"
    else:
        macro_suffix = "redInter"

    feature_suffix = (
        "ols3_only_mode" 
        if regime_cfg.ols3_only_mode 
        else f"{industry_suffix}_{macro_suffix}"
    )

    if regime_cfg.mode == "full":
        feature_panel_path = f"{cache_cfg.cache_dir}/feature_panel_{regime_cfg.mode}_{feature_suffix}.parquet"
        feature_cols_path = f"{cache_cfg.cache_dir}/feature_cols_{regime_cfg.mode}_{feature_suffix}.pkl"
    else:
        feature_panel_path = f"{cache_cfg.cache_dir}/feature_panel_{regime_cfg.mode}.parquet"
        feature_cols_path = f"{cache_cfg.cache_dir}/feature_cols_{regime_cfg.mode}.pkl"

    grid_suffix = "baseGrid" if not grid_cfg.use_extended_grids else f"extGrid"
    model_suffix = "allModels" if model_cfg.run_all_models else "selModels"

    for i in ["expanding","rolling"]:
        pred_window_path = (
            f"{regime_cfg.mode}" #_mode-{window_cfg.window_type}_window
            if regime_cfg.mode=="coding" 
            else f"{regime_cfg.mode}_mode-{i}_window/{feature_suffix}_{model_suffix}_{grid_suffix}" #window_cfg.window_type
        )
        pred_path = f"output/{pred_window_path}"
        all_predictions_path = f"{pred_path}/all_predictions.parquet"
        all_predictions_with_fama_path = f"{pred_path}/all_predictions_fama_french.parquet"
        yearly_predictions_path = f"{pred_path}/predictions"

        evaluation_path = f"{pred_path}/evaluation"

        visualization_path = f"{pred_path}/visualization"
    # ------------------------------------------------------------------
    # 
    # ------------------------------------------------------------------













    if not Path(all_predictions_with_fama_path).exists():
        if run_ctrl_cfg.load_predictions and Path(all_predictions_path).exists() and has_expected_prediction_files(yearly_predictions_path):
            predictions = maybe_load_parquet(all_predictions_path, enabled=True)
            fama_french_charas_df = maybe_load_parquet(fama_french_charas_path, enabled=True)

            all_predictions_with_fama = create_evaulation_dataset(
                predictions=predictions,
                fama_french_charas_df=fama_french_charas_df,
                output_dir=pred_path
            )
        else: 
            raise KeyError("missing data")
    else:
        all_predictions_with_fama = maybe_load_parquet(all_predictions_with_fama_path, enabled=True)


    """
    evaluation = evaluate_predictions(
        predictions=all_predictions_with_fama,
        regime_config=regime_cfg,
        eval_config=eval_cfg,
        output_dir=pred_path,
        n_quantiles=10,
        save_outputs=True,
        feature_importance_dir=f"{pred_path}/feature_importance" ,
    )    
    """