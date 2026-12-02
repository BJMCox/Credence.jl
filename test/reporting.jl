using Optimization, OptimizationOptimJL

@testset "Fit and belief summaries retain usable results" begin
    beliefs = (
        Approximate(:location, Mean(), 0.5; scale=2.0),
        Hard(:spread, Std(), Between(0.5, 1.5)),
    )
    candidates = (
        Candidate(:normal, p -> asmeasure(Normal(p[1], 1.0)), [0.0]),
        Candidate(Symbol("<failure>"), _ -> error("builder failure"), [0.0]),
        Candidate(:wide, p -> asmeasure(Normal(p[1], 2.0)), [0.0]),
    )
    problem = Elicitation(beliefs, candidates)
    report = fit(Xoshiro(72), problem)
    validation = validate(Xoshiro(73), report)
    fits = Credence.fit_summary(report)
    @test fits[1] == (id=(:normal, 1), parameters=(0.0,), status=:evaluated, error=nothing)
    @test fits[2].status == :failed && fits[2].error === report.results[2].error
    optimized = fit(
        Xoshiro(74),
        Elicitation((first(beliefs),), (first(candidates),)),
        NelderMead();
        maxiters=1000,
    )
    @test Credence.fit_summary(optimized)[1].status == optimized.results[1].solver.retcode
    rows = Credence.belief_summary(validation; result_id=(:normal, 1))
    @test rows[1] == (
        result_id=(:normal, 1),
        belief_id=:location,
        target=0.5,
        value=0.0,
        lower=0.0,
        upper=0.0,
        evidence=:analytic,
        status=:target,
        discrepancy=0.25,
        error=nothing,
    )
    @test rows[2].target == (0.5, 1.5) &&
          rows[2].value == 1.0 &&
          rows[2].status == :satisfied
    failed = Credence.belief_summary(validation; result_id=(Symbol("<failure>"), 1))
    @test all(
        row -> row.status == :undefined && row.value === nothing && row.error !== nothing,
        failed,
    )
    selection =
        select(report, (:normal, 1); validation, rationale="Reviewed mean and spread")
    @test report[(:normal, 1)] === report.results[1]
    @test validation[(:normal, 1), :spread].estimate.value == 1.0
    normal, failure, wide = candidate_summary(validation)
    @test normal.selectable && isempty(normal.blockers)
    @test !failure.selectable && failure.error === report[(Symbol("<failure>"), 1)].error
    @test !wide.selectable && only(wide.blockers).belief_id == :spread
    @test only(wide.blockers).value == 2.0
    @test_throws "value 2.0" select(
        report,
        wide.id;
        validation,
        rationale="Review the spread",
    )
    @test all((problem, report.results[1], selection)) do value
        text = repr(MIME"text/plain"(), value)
        length(text) < 200 && !occursin("var\"", text)
    end
    @test occursin("Candidate fits", repr(MIME"text/plain"(), report))
    text = repr(MIME"text/plain"(), validation)
    @test occursin("Belief checks", text) && occursin("≈ 0.5", text)
    @test occursin("[0.5, 1.5]", text) && occursin("undefined", text)
    html = repr(MIME"text/html"(), validation)
    @test occursin("<table>", html) && occursin("&lt;failure&gt;", html)
    @test !occursin("<failure>", html)
end
