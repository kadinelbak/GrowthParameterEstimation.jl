# Progress Tracker

Update this file after every meaningful implementation
change.

## Current Phase

- Documentation implementation completed - Added docstrings to all modules and created external tutorial documentation
- Feature development initiated - Enhanced function tour notebook with staged pipeline example

## Current Goal

- Establish comprehensive context for GrowthParameterEstimation.jl package
- All context files now contain repository-specific information
- Begin implementing prioritized features based on established specifications

## Completed

- Created context directory with all required files
- Populated project-overview.md with package description from README
- Updated architecture-context.md with actual package structure and dependencies
- Filled code-standards.md with Julia-specific formatting and conventions
- Updated ai-workflow-rules.md with Julia package development guidelines
- Created current-issues.md template for tracking known issues
- Set up feature-specs directory for future feature specifications
- Incorporated future development plans from PLAN_FOR_BUILDABLE_MODELS.md into current-issues.md
- Removed GUI remnants from main branch (confirmed examples/gui directory does not exist)
- Updated context files to remove GUI references
- Removed legacy ODE RHS functions from Models module exports
- Updated registry to use composable_model_spec with builder functions instead of _ode_adapter
- Removed _ode_adapter function as it's no longer needed
- Enhanced function tour notebook with staged pipeline example demonstrating parameter inheritance
- Treated fitting (Dec 2026): `fit_model`/`predict_model` accept Exposure objects and any real vectors; `build_conditions` coculture start state and dose fixes; dose-response tutorial, example data, and function tour section

## In Progress

- Implementing ENHANCED_FUNCTION_TOUR_STAGED_PIPELINE feature specification
- Adding staged pipeline example to function_tour.ipynb notebook

## Next Up

- Complete implementation of staged pipeline example in function tour
- Identify and document current issues in the package
- Begin feature development using established context

## Open Questions

- What specific features or improvements should be prioritized for this package?
- Are there any known bugs or issues that need immediate attention?
- What version is the package currently targeting for release?

## Architecture Decisions

- Used standard Julia package structure with src/ organized by concern
- Leveraged existing dependencies: DifferentialEquations.jl, OrdinaryDiffEq.jl, Optimization.jl, DataFrames.jl
- Maintained backward compatibility in public API as shown in exports
- Provides programmatic API for accessibility (GUI removed from main branch)
- Designed workflow system with staged fitting and parameter inheritance capabilities
