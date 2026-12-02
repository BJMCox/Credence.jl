"""
    fit_summary(report)

Return one named row per fit result, containing its ID, fitted parameters, solver
status, and error. Results evaluated without optimization have status `:evaluated`.
"""
fit_summary(report::FitReport) = map(report.results) do result
    (;
        id=result.id,
        parameters=result.parameters,
        status=_fit_status(result),
        error=result.error,
    )
end

function _fit_status(result)
    result.error === nothing || return :failed
    result.solver === nothing && return :evaluated
    result.solver.retcode
end

"""
    belief_summary(validation; result_id=nothing)

Return one named row per retained belief check. Rows contain result and belief IDs,
targets or bounds, achieved values and enclosures, evidence, status, RMS scaled
approximate-target discrepancy, and errors. Set `result_id` to restrict the rows.
"""
function belief_summary(validation::Validation; result_id=nothing)
    report = _fit_report(validation.report)
    NamedTuple[
        _belief_row(result.id, belief, check) for
        (result, checks) in zip(report.results, validation.checks) if
        result_id === nothing || result.id == result_id for
        (belief, check) in zip(report.problem.beliefs, checks)
    ]
end

"""
    candidate_summary(validation)

Return one row per fitted result with its `id`, `selectable` flag, belief `blockers`,
and any fit or projection `error`. `selectable` applies to the `:accepted` role.
Blockers use the same fields as `belief_summary`.
"""
function candidate_summary(validation::Validation)
    report = _fit_report(validation.report)
    issue = _projection_issue(validation.report)
    map(report.results, validation.checks) do result, checks
        error = result.error
        blockers = if error === nothing
            _acceptance_blockers(result, report.problem.beliefs, checks)
        else
            ()
        end
        if error === nothing && issue !== nothing
            error = ArgumentError(issue)
        end
        (; id=result.id, selectable=error === nothing && isempty(blockers), blockers, error)
    end
end

_acceptance_blockers(result, beliefs, checks) = Tuple(
    _belief_row(result.id, belief, check) for (belief, check) in zip(beliefs, checks) if
    _blocks_acceptance(result.candidate, check)
)

function _acceptance_message(id, blockers)
    sprint() do io
        print(io, "cannot accept result ", repr(id))
        compact = IOContext(io, :compact=>true, :limit=>true)
        for row in blockers
            print(io, "\n  ", repr(row.belief_id), " (", row.status, "), target ")
            show(compact, row.target)
            if row.value !== nothing
                print(io, ", value ")
                show(compact, row.value)
                if !isequal(row.lower, row.upper)
                    print(io, ", enclosure ")
                    show(compact, (row.lower, row.upper))
                end
            end
        end
    end
end
_summary_target(belief::Approximate) = belief.target
_summary_target(belief::Hard) = _bounds(belief.relation)
function _belief_row(result_id, belief, check)
    estimate = check.estimate
    value, lower, upper, evidence = nothing, nothing, nothing, nothing
    discrepancy = nothing
    if estimate !== nothing
        value, lower, upper, evidence =
            estimate.value, estimate.lower, estimate.upper, estimate.evidence
        if belief isa Approximate
            discrepancy = sqrt(_discrepancy(belief, value))
        end
    end
    (;
        result_id,
        belief_id=belief.id,
        target=_summary_target(belief),
        value,
        lower,
        upper,
        evidence,
        status=check.status,
        discrepancy,
        error=check.error,
    )
end

function Base.show(io::IO, problem::Elicitation)
    print(
        io,
        "Elicitation(",
        length(problem.beliefs),
        " beliefs, ",
        length(problem.candidates),
        " candidates)",
    )
end
function Base.show(io::IO, report::FitReport)
    failures = count(result -> result.error !== nothing, report.results)
    print(io, "FitReport(", length(report.results), " results, ", failures, " failed)")
end
function Base.show(io::IO, result::FitResult)
    print(io, "FitResult(")
    show(io, result.id)
    print(io, ", ", _fit_status(result), ")")
end
function Base.show(io::IO, validation::Validation)
    checks = Iterators.flatten(validation.checks)
    states = (:satisfied, :target, :violated, :inconclusive, :undefined, :pending)
    counts = [
        string(count(check -> check.status == state, checks), " ", state) for
        state in states if any(check -> check.status == state, checks)
    ]
    print(io, "Validation(", length(validation.checks), " results")
    isempty(counts) || print(io, "; ", join(counts, ", "))
    print(io, ")")
end
function Base.show(io::IO, selection::Selection)
    print(io, "Selection(")
    show(io, _fit_report(selection.report).results[selection.index].id)
    print(io, ", ", selection.role, ")")
end
Base.show(io::IO, ::MIME"text/plain", value::Union{Elicitation,FitResult,Selection}) =
    show(io, value)
"""
    priorplot(report_or_validation, [target]; bounds, xlabel)

Overlay the fitted prior densities on a common finite interval `bounds=(lower, upper)`.
Pass a parameter name or `VarName` for a named scalar marginal. Omit the target for
scalar fits without parameter names. The plot includes successful fits, including
fits that fail a belief check, so their densities can be compared.

Load a Makie backend such as CairoMakie to use this function. It returns a Makie
`Figure`. Each plotted measure must be a normalized continuous scalar law.
"""
function priorplot end
