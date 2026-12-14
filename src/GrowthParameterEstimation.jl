module GrowthParameterEstimation

# Include submodules
include("data.jl")
include("exposure.jl")
include("models.jl")
include("registry.jl")
include("simulation.jl")
include("observation.jl")
include("fitting.jl")
include("joint_summary.jl")
include("analysis.jl")
include("identifiability.jl")
include("workflow.jl")
include("control.jl")
# include("models_legacy.jl")  # Remove legacy ODE RHS functions for backward compatibility

using .DataLayer
using .Exposure
using .Models
using .Registry
using .Simulation
using .Observation
using .Fitting
using .JointSummary
using .Analysis
using .Identifiability
using .Workflow
using .Control

export
    # Data layer
    REQUIRED_COLUMNS, STRICT_REQUIRED_METADATA, load_timeseries, normalize_schema, validate_timeseries,

    validate_required_metadata,
    # Drug exposure layer
    AbstractExposure, ConstantExposure, PulseExposure, SteppedExposure, DecayingExposure,
    build_exposure, evaluate_exposure,

    # Model registry + simulation API
    ModelSpec, register_model!, register_model, register_models_from_file!, get_model, list_models, models_by_family,
    SimulationResult, SweepGrid, SweepResult, simulate, run_sweep,

    # Observation API
    ObservationSpec, observed_signal, viable_total, sum_states,

    # Model functions
    # Note: Legacy ODE RHS functions (logistic_growth!, gompertz_growth!, exponential_growth!, etc.) 
    # have been removed. Use the composable API instead:
    # - build_logistic() instead of logistic_growth!
    # - build_gompertz() instead of gompertz_growth!
    # - build_exponential() instead of exponential_growth!
    # - See Models module for other available builders

    # Fitting functions
    setUpProblem, calculate_bic, pQuickStat, run_single_fit,
    compare_models, compare_datasets, compare_models_dict, fit_three_datasets, fit_model, fit_condition,
    predict_model,
    run_joint_fit, run_joint_multistart, profile_joint_fit_bounds,
    profile_joint_fit_bounds_two_sided, compare_joint_models_dict,
    summarize_joint_bic, summarize_joint_bic_by_group, summarize_joint_parameter_stability,
    summarize_pooling_bic, symmetric_relative_pair,

    # Analysis functions
    leave_one_out_validation, k_fold_cross_validation, parameter_sensitivity_analysis,
    residual_analysis, enhanced_bic_analysis,

    # Identifiability APIs
    ObservationMap, IdentifiabilityConfig,
    validate_observation_map, generate_multistarts,
    prediction_vector, prediction_jacobian, fisher_information,
    global_sensitivity_analysis, profile_likelihood, paired_profile_likelihood,
    hierarchical_joint_fit, bootstrap_joint_fit, synthetic_recovery_benchmark,
    practical_identifiability_report, structural_identifiability,
    structural_identifiability_report,

    # End-to-end workflow APIs
    FitCondition, PipelineConfig, PipelineStage,
    default_config, save_config, load_config,
    default_stages, default_population_stages, default_population_cellline_stages, summarize_datasets,
    validate_strict_schema, generate_qc_report, save_qc_report,
    preflight_data_quality, save_preflight_report,
    save_run_manifest, load_run_manifest, bootstrap_stage_uncertainty,
    build_conditions, fit, rank_models, plot_topk, export_results, run_pipeline, run_staged_pipeline,

    # Control handoff APIs
    ControlModel, controlled_model, control_rhs, control_rhs!, mpc_functions,
    discrete_dynamics, InputSchedule, simulate_schedule, schedule_ensemble,
    parameter_sets, control_model_summary, save_control_model

function __init__()
    Registry.register_builtin_models!()
end

end # module GrowthParameterEstimation
