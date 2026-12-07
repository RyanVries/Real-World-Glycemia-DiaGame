includet("DataLoader.jl")

using .DataLoader: load_DiaGame_CGM_metrics, load_DiaGame_data, add_features_DiaGame
using Clustering, MixedModels, GLM, HypothesisTests, Impute
using StatsBase, DataFrames, CairoMakie, Random
using ManifoldLearning, MultivariateStats
using Optim, Statistics, Distributions, LinearAlgebra
using HypothesisTests, Colors
using Dates
using OrderedCollections: OrderedDict

folder_visualizations = "visualizations"
if !isdir(folder_visualizations)
    mkdir(folder_visualizations)
end

metric_data = load_DiaGame_CGM_metrics(per_day=true)
metric_data = select(metric_data,Not(all.(eachcol(ismissing.(metric_data)))))
full_data = add_features_DiaGame(metric_data)

colors = [RGB(0.0, 0.627, 0.529), RGB(0.569, 0.820, 0.761), RGB(0.235,0.329,0.533), RGB(0.953,0.608,0.498), RGB(0.6000, 0.8510, 0.8118)];


############################################################################################################
function fit_lmm(full_data::DataFrame, formula_str; REML=false, contrast_coding=Dict{Symbol,Any}())
    # Fit the linear mixed model
    model = MixedModels.fit(MixedModel, formula_str, full_data, REML = REML, contrasts = contrast_coding)
    return model
end

function fit_lmm_bootstrap(full_data::DataFrame, formula_str; n_bootstrap=100, REML=false, contrast_coding=Dict{Symbol,Any}())
    m1 = fit(MixedModel, formula_str, full_data; REML=REML, contrasts=contrast_coding)
    rng = MersenneTwister(1234321);
    samp = parametricbootstrap(rng, n_bootstrap, m1)
    return samp
end

function plot_bootstrap_estimates(samp, parameters, title::String)
    num_axis = Int(ceil(sqrt(length(parameters))))
    tbl = samp.tbl
    fig = Figure()
    for ax in eachindex(parameters)
        parameter = parameters[ax]
        ay_num = (ax - 1) % num_axis + 1
        ax_num = div(ax - 1, num_axis) + 1
        ax_plot = Axis(fig[ax_num, ay_num], xlabel=string(parameter), ylabel="Density", xticklabelrotation=45*(pi/180))
        CairoMakie.density!(ax_plot, Tables.getcolumn(tbl,parameter), color=:black, linewidth=2)
    end
    display(fig)
    return fig
end

################# Experiment 0: Determine required transformations ###########################
function distribution_response_var(full_data::DataFrame, response_var::Symbol)
    # Check if the response variable is normally distributed
    response_data = full_data[!, response_var]
    response_data = Float64.(response_data[.!ismissing.(response_data)])
    normality_test = ShapiroWilkTest(response_data)
    fig = Figure()
    ax = Axis(fig[1, 1], title="Distribution of $(response_var), p=$(round(pvalue(normality_test), digits=4))", xlabel=string(response_var), ylabel="Density")
    CairoMakie.hist!(ax, response_data, bins=30, color=:blue, alpha=0.2, label="Histogram")
    ax2 = Axis(fig[1, 2], title="Q-Q Plot of $(response_var)", xlabel="Theoretical Quantiles", ylabel="Sample Quantiles")
    CairoMakie.qqplot!(ax2, Normal, response_data, qqline = :identity, label="Q-Q Plot")
    display(fig)
    println("Normality test p-value for $(response_var): ", pvalue(normality_test))
    return nothing
end

function distribution_response_var(response_data::Vector{<:Real}, response_var::Symbol)
    # Check if the response variable is normally distributed
    response_data = Float64.(response_data[.!ismissing.(response_data)])
    normality_test = ShapiroWilkTest(response_data)
    fig = Figure()
    ax = Axis(fig[1, 1], title="Distribution of $(response_var), p=$(round(pvalue(normality_test), digits=4))", xlabel=string(response_var), ylabel="Density")
    CairoMakie.hist!(ax, response_data, bins=30, color=:blue, alpha=0.2, label="Histogram")
    ax2 = Axis(fig[1, 2], title="Q-Q Plot of $(response_var)", xlabel="Theoretical Quantiles", ylabel="Sample Quantiles")
    CairoMakie.qqplot!(ax2, Normal, response_data, qqline = :identity, label="Q-Q Plot")
    display(fig)
    println("Normality test p-value for $(response_var): ", pvalue(normality_test))
    return nothing
end


function BoxCox_likelihood(y::Vector{<:Real}, λ::Real)
    # Compute the log-likelihood of the Box-Cox transformed data
    if any(y .<= 0)
        return -Inf
    end

    y_transformed = BoxCox_transform(y, λ)

    μ = mean(y_transformed)
    σ2 = var(y_transformed)
    n = length(y)

    log_likelihood = -n/2 * log(2π*σ2) - sum((y_transformed .- μ).^2) / (2σ2) + (λ - 1) * sum(log.(y))
    return log_likelihood
end

function BoxCox_transform(y::Vector{}, λ::Float64; ignore_missing::Bool=false)
    if λ == 0
        if ignore_missing
            return map(v -> ismissing(v) ? missing : log(v), y)
        else
            return log.(y)
        end
    else
        if ignore_missing
            return map(v -> ismissing(v) ? missing : (v ^ λ - 1) / λ, y)
        else
            return (y .^ λ .- 1) ./ λ
        end
    end
end

function inverse_BoxCox_transform(y_transformed, λ::Float64; ignore_missing::Bool=false)
    if λ == 0
        if ignore_missing
            return map(v -> ismissing(v) ? missing : exp(v), y_transformed)
        else
            return exp.(y_transformed)
        end
    else
        if ignore_missing
            return map(v -> ismissing(v) ? missing : ((λ*v) + 1) ^ (1/λ), y_transformed)
        else
            return ((λ .* y_transformed) .+ 1) .^ (1/λ)
        end
    end
end

function Optimize_BoxCox_lambda(
    y::Vector{<:Real}; 
    lambda_range::Tuple{Real, Real} = (-5.0, 5.0),
    method=:brent  # :brent for 1D optimization, :nelder_mead for robustness
)
    
    # Check for positive values
    if any(y .<= 0)
        error("Box-Cox transformation requires all values to be positive. Min value: $(minimum(y))")
    end
    
    # Define objective function (negative log-likelihood for minimization)
    objective(lambda) = -BoxCox_likelihood(y, lambda)
    
    # Optimize
    if method == :brent
        result = optimize(objective, lambda_range[1], lambda_range[2], Brent())
    elseif method == :nelder_mead
        result = optimize(objective, [0.0], NelderMead())
    else
        result = optimize(objective, [0.0], BFGS())
    end
    
    optimal_lambda = Optim.minimizer(result)[1]
    max_loglikelihood = -Optim.minimum(result)
    
    return (
        lambda = optimal_lambda,
        loglikelihood = max_loglikelihood,
        converged = Optim.converged(result),
        result = result
    )
end

# Check distributions of response variables
distribution_response_var(full_data, :Mean) #Normality rejected
distribution_response_var(full_data, :SD) #Normality rejected
distribution_response_var(full_data, :CV) #Normality accepted
distribution_response_var(full_data, :MAGE) #Normality rejected
distribution_response_var(full_data, :In_Range_70_180) #Normality rejected


#Optimize Box-Cox lambda for rejected distributions
result_Mean = Optimize_BoxCox_lambda(Float64.(full_data[.!ismissing.(full_data[:,:Mean]), :Mean]))
result_SD = Optimize_BoxCox_lambda(Float64.(full_data[.!ismissing.(full_data[:,:SD]), :SD]))
result_MAGE = Optimize_BoxCox_lambda(Float64.(full_data[.!ismissing.(full_data[:,:MAGE]), :MAGE]))
full_data[:,:In_Range_70_180] .= full_data[.!ismissing.(full_data[:,:In_Range_70_180]), :In_Range_70_180] .+ 0.0001 #Shift to make all values positive
result_In_Range_70_180 = Optimize_BoxCox_lambda(Float64.(full_data[.!ismissing.(full_data[:,:In_Range_70_180]), :In_Range_70_180]))

lambda_mean = result_Mean.lambda
lambda_SD = result_SD.lambda
lambda_MAGE = result_MAGE.lambda
lambda_In_Range_70_180 = result_In_Range_70_180.lambda

#Retest normality after Box-Cox transformation
full_data[:,:Mean_boxcox] = BoxCox_transform(Float64.(full_data[!, :Mean]), lambda_mean)
distribution_response_var(full_data, :Mean_boxcox) #Normality accepted
full_data[:,:SD_boxcox] = BoxCox_transform(Float64.(full_data[!, :SD]), lambda_SD)
distribution_response_var(full_data, :SD_boxcox) #Normality accepted
full_data[:,:MAGE_boxcox] = BoxCox_transform(full_data[!, :MAGE], lambda_MAGE; ignore_missing=true)
distribution_response_var(full_data, :MAGE_boxcox) #Normality accepted
full_data[:,:In_Range_70_180_boxcox] = BoxCox_transform(Float64.(full_data[!, :In_Range_70_180]), lambda_In_Range_70_180)
distribution_response_var(full_data, :In_Range_70_180_boxcox) #Normality rejected

################# Experiment 1: Multilevel Variance Decomposition ###########################
#Experiment: Visualization of CGM heterogeneity (spaghetti plot and distribution of metrics per treatment regimen)
using KernelDensity
function create_spaghetti_plot(full_data::DataFrame, metric::Symbol, time_var::Symbol, id_var::Symbol, treatment_var::Symbol, treatment_labels::Vector{String}=String[]; xlabel::String="Study Day", ylabel::String="")
    fig_spaghetti = Figure(size = (1000, 600))
    
    if ylabel == ""
        ylabel = string(metric)
    end

    ax_spaghetti = Axis(fig_spaghetti[1, 1], 
                        title="Spaghetti Plot of $(string(metric)) over Time by Treatment Regimen", 
                        xlabel=xlabel, 
                        ylabel=ylabel)
    
    ax_distribution = Axis(fig_spaghetti[1, 2], 
                          title="Distribution", 
                          xlabel="Density",
                          ylabel="",
                          yticklabelsvisible=false,
                          width=150)

    treatment_groups = sort(unique(full_data[!, treatment_var]))
    colors_plot = colors[Not(2)]
    colors_plot = colors_plot[1:length(treatment_groups)]
    
    all_values = full_data[!, metric]
    y_min, y_max = extrema(all_values)
    y_range = y_max - y_min
    y_buffer = y_range * 0.05
    
    # Handle date conversion
    time_values = full_data[!, time_var]
    is_date = eltype(time_values) <: Union{Date, DateTime}
    
    if is_date
        min_date = minimum(time_values)
        time_numeric = Dates.value.(time_values .- min_date)
        full_data_plot = copy(full_data)
        full_data_plot[!, :time_numeric] = time_numeric
        time_plot_var = :time_numeric
    else
        full_data_plot = full_data
        time_plot_var = time_var
    end
    
    for (i, treatment) in enumerate(treatment_groups)
        treatment_data = full_data_plot[full_data_plot[!, treatment_var] .== treatment, :]
        
        # Spaghetti lines
        for id in unique(treatment_data[!, id_var])
            id_data = treatment_data[treatment_data[!, id_var] .== id, :]
            sort!(id_data, time_plot_var)
            CairoMakie.lines!(ax_spaghetti, id_data[!, time_plot_var], id_data[!, metric], 
                            color = (colors_plot[i], 0.3))
        end
        
        # Mean trajectory
        mean_trajectory = combine(groupby(treatment_data, time_plot_var), metric => mean => :Mean_metric)
        sort!(mean_trajectory, time_plot_var)
        CairoMakie.lines!(ax_spaghetti, mean_trajectory[!, time_plot_var], mean_trajectory[!, :Mean_metric], 
                         color = colors_plot[i], linewidth=4, label=string(treatment))
        
        # Density curve
        metric_values = treatment_data[!, metric]
        kde_result = kde(metric_values)
        
        CairoMakie.lines!(ax_distribution, kde_result.density, kde_result.x,
                         color = colors_plot[i], 
                         linewidth = 2)
        
        CairoMakie.band!(ax_distribution, 
                        zeros(length(kde_result.density)), 
                        kde_result.density, 
                        kde_result.x,
                        color = (colors_plot[i], 0.3))
    end
    
    # Format x-axis for dates
    if is_date
        date_values = sort(unique(full_data[!, time_var]))
        date_numeric = Dates.value.(date_values .- minimum(date_values))
        
        n_ticks = min(10, length(date_values))
        tick_indices = round.(Int, range(1, length(date_values), length=n_ticks))
        tick_positions = date_numeric[tick_indices]
        tick_labels = Dates.format.(date_values[tick_indices], "mm/dd")
        
        ax_spaghetti.xticks = (tick_positions, tick_labels)
    end
    
    # Link axes
    linkyaxes!(ax_spaghetti, ax_distribution)
    ylims!(ax_spaghetti, y_min - y_buffer, y_max + y_buffer)
    
    # Legend
    elements = [PolyElement(polycolor = colors_plot[i]) for i in 1:length(treatment_groups)]
    labels = treatment_labels != String[] ? treatment_labels : string.(treatment_groups)
    CairoMakie.Legend(fig_spaghetti[1, 3], elements, labels, "Treatment Regimens")
    
    return fig_spaghetti
end

#Create spaghetti plots for Metrics
full_data[:,:Day] = similar(full_data[!, :Date], Int) 
for ID in unique(full_data[!, :ID])
    first_date = minimum(full_data[full_data[!, :ID] .== ID, :Date])
    full_data[full_data[!, :ID] .== ID, :Day] .= 1 .+ Dates.value.(full_data[full_data[!, :ID] .== ID, :Date] .- first_date)
    full_data[ismissing.(full_data[:,:MAGE]) .&& full_data[!, :ID] .== ID, :MAGE] .= mean(skipmissing(full_data[full_data[!, :ID] .== ID, :MAGE])) #Impute missing MAGE values with mean
end

full_data[!,:MAGE] = disallowmissing(full_data[:,:MAGE]) #Ensure MAGE is Float64
full_data[:,:Treatment] = map(row -> row[:Type] == "DM2" ? 2 : 1, eachrow(full_data))
full_data[full_data[!,:Type] .== "DM2" .&& full_data[!,:TDID] .> 0.0, :Treatment] .= 3
filtered_data = full_data[full_data[!,:Day] .<= 13, :]

fig_spaghetti_CV = create_spaghetti_plot(filtered_data, :CV, :Day, :ID, :Treatment, ["Type 1 Diabetes", "Insulin-Independent Type 2 Diabetes", "Insulin-Dependent Type 2 Diabetes"]; ylabel="Coefficient of Variation [%]")
#display(fig_spaghetti_CV)
save(joinpath(folder_visualizations, "spaghetti_plot_CV.svg"), fig_spaghetti_CV)

fig_spaghetti_Mean = create_spaghetti_plot(filtered_data, :Mean, :Day, :ID, :Treatment, ["Type 1 Diabetes", "Insulin-Independent Type 2 Diabetes", "Insulin-Dependent Type 2 Diabetes"]; ylabel="Mean Glucose Level [mg/dL]")
#display(fig_spaghetti_Mean)
save(joinpath(folder_visualizations, "spaghetti_plot_Mean.svg"), fig_spaghetti_Mean)

fig_spaghetti_SD = create_spaghetti_plot(filtered_data, :SD, :Day, :ID, :Treatment, ["Type 1 Diabetes", "Insulin-Independent Type 2 Diabetes", "Insulin-Dependent Type 2 Diabetes"]; ylabel="Standard Deviation [mg/dL]")
#display(fig_spaghetti_SD)
save(joinpath(folder_visualizations, "spaghetti_plot_SD.svg"), fig_spaghetti_SD)

fig_spaghetti_MAGE = create_spaghetti_plot(filtered_data, :MAGE, :Day, :ID, :Treatment, ["Type 1 Diabetes", "Insulin-Independent Type 2 Diabetes", "Insulin-Dependent Type 2 Diabetes"]; ylabel="Mean Amplitude of Glycemic Excursions [mg/dL]")
#display(fig_spaghetti_MAGE)
save(joinpath(folder_visualizations, "spaghetti_plot_MAGE.svg"), fig_spaghetti_MAGE)

######################### Experiment 1.5: Distribution of CGM metrics by treatment regimen ##########################
function plot_metric_distribution_by_treatment(full_data::DataFrame, metrics::Vector{Symbol}, metric_labels::Vector{String}, treatment_var::Symbol, treatment_labels::Vector{String}=String[]; xlabel::String="", ylabel::String="", legend_title::String="", plot_title::String="", marker_function::Function = mean, show_points::Bool=false)
    fig = Figure(size = (1000, 600))
    ax = Axis(fig[1, 1], 
              title=isempty(plot_title) ? "Distribution of CGM Metrics by Treatment Regimen" : plot_title, 
              xlabel=isempty(xlabel) ? "CGM Metric" : xlabel, 
              ylabel=isempty(ylabel) ? "Value" : ylabel)
    
    treatment_groups = sort(unique(full_data[!, treatment_var]))
    colors_plot = colors[Not(2)]
    colors_plot = colors_plot[1:length(treatment_groups)]
    
    n_metrics = length(metrics)
    n_treatments = length(treatment_groups)
    
    violin_width = 0.7 / n_treatments
    dodge_amount = violin_width * 1.1
    
    for (i, treatment) in enumerate(treatment_groups)
        treatment_data = full_data[full_data[!, treatment_var] .== treatment, :]
        
        for (j, metric) in enumerate(metrics)
            metric_values = treatment_data[!, metric]
            metric_values = collect(skipmissing(metric_values))
            
            if !isempty(metric_values)
                offset = (i - (n_treatments + 1) / 2) * dodge_amount
                x_pos = j + offset
                
                # Violin plot
                violin!(ax, fill(x_pos, length(metric_values)), metric_values, width = violin_width, color = (colors_plot[i], 0.6),
                       strokecolor = colors_plot[i], strokewidth = 2, side = show_points ? :left : :both)  # Can use :left or :right for raincloud
                
                # Optional: Add individual points with jitter
                if show_points
                    # Add small random jitter to x positions
                    jitter_amount = violin_width * 0.15
                    x_jittered = x_pos .+ (rand(length(metric_values)) .- 0.5) .* jitter_amount
                    
                    scatter!(ax, x_jittered, metric_values, color = (colors_plot[i], 0.4), markersize = 5, strokewidth = 0)
                end
                
                # Add mean marker
                #mean_val = mean(metric_values)
                mean_val = marker_function(metric_values)
                scatter!(ax, [x_pos], [mean_val], color = :white, strokecolor = :black, strokewidth = 2, markersize = 10, marker = :diamond)
            end
        end
    end
    
    ax.xticks = (1:n_metrics, metric_labels != String[] ? metric_labels : string.(metrics))
    
    elements = [PolyElement(polycolor = colors_plot[i]) for i in 1:n_treatments]
    labels = treatment_labels != String[] ? treatment_labels : string.(treatment_groups)
    Legend(fig[1, 2], elements, labels, isempty(legend_title) ? "Treatment Regimen" : legend_title)
    
    return fig
end

metrics_to_plot = [:CV, :Mean, :SD, :MAGE]
fig_metric_distribution = plot_metric_distribution_by_treatment(full_data, metrics_to_plot, ["CV\n[%]", "Mean\n[mg/dL]", "SD\n[mg/dL]", "MAGE\n[mg/dL]"], :Treatment, 
["Type 1 Diabetes", "Insulin-Independent Type 2 Diabetes", "Insulin-Dependent Type 2 Diabetes"]; ylabel="Value", show_points=true)
save(joinpath(folder_visualizations, "CGM_metric_distribution_by_treatment.svg"), fig_metric_distribution)


################# Experiment 1.75: Variance Decomposition ###########################
function variance_decomposition(full_data::DataFrame, formula_str)
    model = fit_lmm(full_data, formula_str)

    vc = VarCorr(model)

    random_effects_var = vc.σρ.ID.σ[1]^2
    residual_var = vc.s^2
    total_var = random_effects_var + residual_var
    icc = random_effects_var / total_var

    between_participant_perc = 100 * random_effects_var / total_var
    within_participant_perc = 100 * residual_var / total_var

    println("\nVariance Decomposition for $(formula_str):")
    println("Between-participant (random intercept): $random_effects_var ($(round(between_participant_perc, digits=1))%)")
    println("Within-participant (residual): $residual_var ($(round(within_participant_perc, digits=1))%)")
    println("ICC: $icc")
    return (random_effects_var=random_effects_var, residual_var=residual_var, icc=icc, between_perc=between_participant_perc, within_perc=within_participant_perc)
end

outcome_Mean = variance_decomposition(filtered_data, @formula(Mean_boxcox ~ 1 + (1|ID)))
outcome_CV = variance_decomposition(filtered_data, @formula(CV ~ 1 + (1|ID)))
outcome_SD = variance_decomposition(filtered_data, @formula(SD_boxcox ~ 1 + (1|ID)))
outcome_MAGE = variance_decomposition(filtered_data, @formula(MAGE_boxcox ~ 1 + (1|ID)))

#Plot variance decomposition results
CairoMakie.activate!(type = "svg")
fig_explained_variance = let fig = CairoMakie.Figure(size = (800, 400))
    metrics = ["Mean", "SD", "CV", "MAGE"]

    ax = CairoMakie.Axis(fig[1, 1], title="Variance Decomposition of CGM Metrics", 
    xlabel="CGM Metric", ylabel="Percentage of Variance Explained [%]", xticks = (1:length(metrics), metrics))
    
    between_perc = [outcome_Mean.between_perc, outcome_SD.between_perc, outcome_CV.between_perc, outcome_MAGE.between_perc]
    within_perc = [outcome_Mean.within_perc, outcome_SD.within_perc, outcome_CV.within_perc, outcome_MAGE.within_perc]

    # Create grouped barplot
    x = 1:length(metrics)
    dodge_gap = 0.0
    bar_width = 0.35
    
    barplot!(ax, x .- bar_width/2 .- dodge_gap/2, between_perc, 
        width = bar_width,
        color = colors[1], 
        label = "Between-participant")
    
    barplot!(ax, x .+ bar_width/2 .+ dodge_gap/2, within_perc, 
        width = bar_width,
        color = colors[3], 
        label = "Within-participant")
    
    axislegend(ax, position = :rt)
    ylims!(ax, 0, 100)
    
    fig
end
display(fig_explained_variance)
save(joinpath(folder_visualizations, "variance_decomposition_CGM_metrics.svg"), fig_explained_variance)


################# Experiment 2: Linear Mixed Models ###########################
function decompose_and_standardize_data(data::DataFrame, id_var::Symbol, standardized_features::Vector{Symbol})
    # Decompose data into within-participant and between-participant components
    grouped_data = groupby(data, id_var)
    mean_function = x -> mean(skipmissing(x))

    output_data = copy(data)
    #calculate between-participant and within-participant features
    for feature in standardized_features
        mean_feature_symbol = Symbol("mean_", string(feature))
        subject_means = combine(grouped_data, feature => mean_function => mean_feature_symbol)
        output_data[!, mean_feature_symbol] = map(id -> subject_means[subject_means[!, id_var] .== id, mean_feature_symbol][1], data[!, id_var])
        
        deviance_feature_symbol = Symbol("deviation_", string(feature))
        output_data[!, deviance_feature_symbol] = similar(data[!, feature], any(ismissing.(data[!, feature])) ? Union{Missing, Float64} : Float64)
        for g in grouped_data
            feature_values = g[!, feature]
            mean_value = mean_function(feature_values)
            output_data[output_data[!, id_var] .== g[1, id_var], deviance_feature_symbol] = (feature_values .- mean_value)    #Commented
            #output_data[output_data[!, id_var] .== g[1, id_var], deviance_feature_symbol] = (feature_values .- mean_value)./std(skipmissing(feature_values))
        end

        output_data[!, mean_feature_symbol] = standardize_data_between_participant(output_data[!, mean_feature_symbol]; ignore_mean=false)
        output_data[!, deviance_feature_symbol] = coalesce.(standardize_data_between_participant(output_data[!, deviance_feature_symbol]; ignore_mean=true), 0.0)  #Commented
        #output_data[!, deviance_feature_symbol] = coalesce.(output_data[!, deviance_feature_symbol], 0.0) #Impute missing deviations with 0 (i.e., no deviation from mean)
    end

    return output_data
end

function standardize_data_between_participant(data::DataFrame; ignore_mean::Bool=false)
    # Standardize the data by centering and scaling
    if ignore_mean
        standardized_data = mapcols(cols -> eltype(cols) <: Number ? cols ./ std(skipmissing(cols)) : cols, data)
    else
        standardized_data = mapcols(cols -> eltype(cols) <: Number ? (cols .- mean(skipmissing(cols))) ./ std(skipmissing(cols)) : cols, data)
    end
    return standardized_data
end

function standardize_data_between_participant(data::AbstractVector{<:Union{Missing, Real}}; ignore_mean::Bool=false)
    if ignore_mean
        return data ./ std(skipmissing(data))
    else
        return (data .- mean(skipmissing(data))) ./ std(skipmissing(data))
    end
end

filtered_full_data = filtered_data[(.!ismissing.(filtered_data[!,:Calories])) .&& (filtered_data[!,:Calories] .>= 1000.0), :] #Filter out participants with low calorie intake reporting
filtered_full_data[:,:CPI] = filtered_full_data[:,:FC]./filtered_full_data[:,:FG]

standardized_full_data = decompose_and_standardize_data(filtered_full_data, :ID, 
    [:Calories, :Carbs, :Fat, :Protein, :Fiber, :Steps, :Steps_prior, :Active_minutes, :Number_Negative, 
    :Number_Positive, :Fraction_Negative, :Insulin_Dose, :Insulin_Dose_Long, :Insulin_Dose_Short, :Carbs_Energy, :Fat_Energy, :Protein_Energy])

population_features = [:BMI, :Age, :Duration_DM, :HOMAIR, :HOMAB, :Resting_HR, :CPI, :TDID]
standardized_full_data[!, population_features] = standardize_data_between_participant(standardized_full_data[!, population_features], ignore_mean=false)

df_filled = copy(standardized_full_data)
df_filled[:, :HOMAIR_normal] = copy(filtered_full_data[:, :HOMAIR])
df_filled[:, :CPI_normal] = copy(filtered_full_data[:, :CPI])


#Add temporal feature transformations
function add_temporal_features(data::DataFrame, feature::Symbol, time_var::Symbol, id_var::Symbol, lags::Vector{Int}; mean_padding::Bool=false)
    """Add lagged features for a specified feature in the DataFrame.
    Args:
    - data: Input DataFrame containing the data.
    - feature: The feature for which to create lagged versions.
    - time_var: The variable representing time (e.g., day).
    - id_var: The variable representing the participant ID.
    - lags: A vector of integers specifying the lag periods (e.g., [1, 2, 3, -1] for 1-day, 2-day, 3-day, or -1 day lags). 
    Note that positive lags will create features for previous time points, while negative lags will create features for future time points!
    - mean_padding: Boolean indicating whether to replace missing lagged values with the mean of the feature.
    Returns:
    - A new DataFrame with the original data and additional lagged features.
    """

    for lag in lags
        lag_feature_symbol = Symbol(string(feature), "_lag_", lag)
        lag_feature_symbol = Symbol(replace(string(lag_feature_symbol), "-" => "neg")) # Replace negative sign for backward compatibility
        data[!, lag_feature_symbol] = similar(data[!, feature], any(ismissing.(data[!, feature])) ? Union{Missing, Float64} : Float64)
        
        grouped_data = groupby(data, id_var)
        for g in grouped_data
            sorted_g = sort(g, time_var)
            feature_values = sorted_g[!, feature]
            lagged_values = lag > 0 ? [fill(missing, lag); feature_values[1:end-lag]] : [feature_values[(1 - lag):end]; fill(missing, -lag)]
            if mean_padding
                lagged_values = coalesce.(lagged_values, mean(skipmissing(feature_values)))
            end
            data[data[!, id_var] .== g[1, id_var], lag_feature_symbol] = lagged_values
        end
    end
    return data

end

lagged_features = [:deviation_Carbs, :deviation_Fiber, :deviation_Steps, :deviation_Number_Negative, :deviation_Number_Positive, :deviation_Insulin_Dose, :deviation_Insulin_Dose_Long, :deviation_Insulin_Dose_Short, :deviation_Carbs_Energy, :deviation_Fat_Energy, :deviation_Protein_Energy]
for feature in lagged_features
    df_filled = add_temporal_features(df_filled, feature, :Day, :ID, [1, -1], mean_padding=true)
end

#Multicolinearity check
function compute_vif(data::DataFrame, features::Vector{Symbol})
    vif_values = Dict{Symbol, Float64}()
    
    for feature in features
        other_features = setdiff(features, [feature])
        
        if length(other_features) == 0
            vif_values[feature] = 1.0
            continue
        end
        
        # Create formula dynamically
        predictors_str = join(string.(other_features), " + ")
        formula_str = "$(string(feature)) ~ $(predictors_str)"
        formula = eval(Meta.parse("@formula($formula_str)"))
        
        try
            model = lm(formula, data)
            r2_value = r2(model)
            
            if r2_value >= 0.9999
                vif = Inf
            else
                vif = 1 / (1 - r2_value)
            end
            
            vif_values[feature] = vif
        catch e
            @warn "Could not compute VIF for $feature: $e"
            vif_values[feature] = NaN
        end
    end
    
    return vif_values
end


features_to_check = [:BMI, :Age, :Duration_DM, :Sex, :HOMAIR, :HOMAB, :Type, :Resting_HR, 
:CPI, :mean_Carbs, :deviation_Carbs, :mean_Fat, :deviation_Fat, :mean_Protein, :deviation_Protein, :mean_Steps,
:deviation_Steps, :mean_Number_Negative,
:deviation_Number_Negative, :mean_Number_Positive, :deviation_Number_Positive, :mean_Insulin_Dose, :deviation_Insulin_Dose, 
:mean_Insulin_Dose_Long, :deviation_Insulin_Dose_Long, :mean_Insulin_Dose_Short, :deviation_Insulin_Dose_Short,
:deviation_Carbs_lag_1, :deviation_Carbs_lag_neg1, :deviation_Fiber_lag_1, :deviation_Fiber_lag_neg1,
:deviation_Steps_lag_1, :deviation_Steps_lag_neg1,
:deviation_Number_Negative_lag_1, :deviation_Number_Negative_lag_neg1, :deviation_Insulin_Dose_lag_1, :deviation_Insulin_Dose_lag_neg1,
:deviation_Insulin_Dose_Long_lag_1, :deviation_Insulin_Dose_Long_lag_neg1, :deviation_Insulin_Dose_Short_lag_1, :deviation_Insulin_Dose_Short_lag_neg1,
:deviation_Carbs_Energy_lag_1, :deviation_Carbs_Energy_lag_neg1, :deviation_Fat_Energy_lag_1, :deviation_Fat_Energy_lag_neg1, :deviation_Protein_Energy_lag_1, :deviation_Protein_Energy_lag_neg1]

vif_results = compute_vif(df_filled, features_to_check)
println("VIF Results:")
for (feature, vif) in vif_results
    println("$(feature): $(round(vif, digits=2))")
end
#Remove features with high VIF (>5)

function distribution_features(data::DataFrame, features::Vector{Symbol})
    if length(features) == 0
        println("No features to check for distribution.")
        return nothing
    elseif length(features) == 1
        println("Checking distribution for feature: $(features[1])")
        distribution_response_var(data, features[1])
    elseif length(features) == 2
        fig = Figure(size=(800, 400))
        correlation = cor(data[!, features[1]], data[!, features[2]])
        ax1 = Axis(fig[1, 1], title="Scatterplot of $(features[1]) & $(features[2]): ρ = $(round(correlation, digits=2))", xlabel=string(features[1]), ylabel=string(features[2]))
        scatter!(ax1, data[!, features[1]], data[!, features[2]], color=:black, markersize=5, strokewidth=0.5)
        display(fig)
    elseif length(features) == 3
        fig = Figure(size=(900, 700))
        ax1 = Axis3(fig[1, 1], title="3D Scatterplot of $(features[1]), $(features[2]) & $(features[3])", xlabel=string(features[1]), ylabel=string(features[2]), zlabel=string(features[3]))
        scatter!(ax1, data[!, features[1]], data[!, features[2]], data[!, features[3]], color=:black, markersize=5, strokewidth=0.5)
        display(fig)
    else
        println("Distribution check for more than 3 features is not implemented. Please check distributions individually or in pairs.")
    end
    return fig
end
distribution_features(df_filled, [:Insulin_Dose_Long, :Insulin_Dose])
distribution_features(df_filled, [:mean_Number_Positive])

#df_filled = copy(filtered_full_data)
df_filled_T2DM = df_filled[df_filled[:,:Type].==:"DM2", :]


distribution_features(df_filled_T2DM, [:HOMAIR, :CV, :SD])
fig_fasting = distribution_features(df_filled_T2DM, [:FI, :FC])
save(joinpath(folder_visualizations, "distribution_fasting_insulin_cpeptide_T2DM.svg"), fig_fasting)

null_model = fit_lmm(df_filled, @formula(CV ~ 1 + (1|ID)); REML = false)

outcome_Mean_T2DM = variance_decomposition(df_filled_T2DM, @formula(Mean_boxcox ~ 1 + (1|ID)))
outcome_CV_T2DM = variance_decomposition(df_filled_T2DM, @formula(CV ~ 1 + (1|ID)))
outcome_SD_T2DM = variance_decomposition(df_filled_T2DM, @formula(SD_boxcox ~ 1 + (1|ID)))
outcome_MAGE_T2DM = variance_decomposition(df_filled_T2DM, @formula(MAGE_boxcox ~ 1 + (1|ID)))

fig_explained_variance_T2DM = let fig = CairoMakie.Figure(size = (800, 400))
    metrics = ["Mean", "SD", "CV", "MAGE"]

    ax = CairoMakie.Axis(fig[1, 1], title="Variance Decomposition of CGM Metrics", 
    xlabel="CGM Metric", ylabel="Percentage of Variance Explained [%]", xticks = (1:length(metrics), metrics))
    
    between_perc = [outcome_Mean_T2DM.between_perc, outcome_SD_T2DM.between_perc, outcome_CV_T2DM.between_perc, outcome_MAGE_T2DM.between_perc]
    within_perc = [outcome_Mean_T2DM.within_perc, outcome_SD_T2DM.within_perc, outcome_CV_T2DM.within_perc, outcome_MAGE_T2DM.within_perc]

    # Create grouped barplot
    x = 1:length(metrics)
    dodge_gap = 0.0
    bar_width = 0.35
    
    barplot!(ax, x .- bar_width/2 .- dodge_gap/2, between_perc, 
        width = bar_width,
        color = colors[1], 
        label = "Between-participant")
    
    barplot!(ax, x .+ bar_width/2 .+ dodge_gap/2, within_perc, 
        width = bar_width,
        color = colors[3], 
        label = "Within-participant")
    
    axislegend(ax, position = :rt)
    ylims!(ax, 0, 100)
    
    fig
end
display(fig_explained_variance_T2DM)
save(joinpath(folder_visualizations, "variance_decomposition_T2DM_CGM_metrics.svg"), fig_explained_variance_T2DM)

function calculate_marginal_R2(model::MixedModels.MixedModel)
    """Calculate the marginal R² for a mixed-effects model, which represents the proportion of variance explained by the fixed effects alone.
    Args:
        model: A fitted MixedModel object from the MixedModels.jl package.
    Returns:
        marginal_R2: The marginal R² value as a percentage, indicating the proportion of variance explained by the fixed effects.
        Method from https://doi.org/10.1111/j.2041-210x.2012.00261.x
    """
    vc = VarCorr(model)

    random_effects_var = vc.σρ.ID.σ[1]^2
    residual_var = vc.s^2
    fixed_var = var(model.X*fixef(model))
    total_var = random_effects_var + residual_var + fixed_var
    marginal_r2 = 100 * fixed_var / total_var
    return marginal_r2
end

function calculate_conditional_R2(model::MixedModels.MixedModel)
    """Calculate the conditional R² for a mixed-effects model, which represents the proportion of variance explained by both fixed and random effects.
    Args:
        model: A fitted MixedModel object from the MixedModels.jl package.
    Returns:
        conditional_R2: The conditional R² value as a percentage, indicating the proportion of variance explained by both fixed and random effects.
        Method from https://doi.org/10.1111/j.2041-210x.2012.00261.x
    """
    vc = VarCorr(model)

    random_effects_var = vc.σρ.ID.σ[1]^2
    residual_var = vc.s^2
    fixed_var = var(model.X*fixef(model))
    total_var = random_effects_var + residual_var + fixed_var
    conditional_r2 = 100 * (fixed_var + random_effects_var) / total_var
    return conditional_r2
end

deleteat!(df_filled_T2DM, findall(isnan.(df_filled_T2DM[!, :deviation_Carbs]))) #Remove rows with missing values for model fitting


model_CV = fit_lmm(df_filled_T2DM, @formula(CV ~ 1 + Treatment + BMI&Treatment + Age + Sex + HOMAIR
+ mean_Fiber + mean_Number_Positive + mean_Insulin_Dose_Short
+ deviation_Carbs + deviation_Steps_lag_1
+ (1|ID)); REML = false, contrast_coding = Dict(:Treatment => DummyCoding()))


ignore_feature_idx = [1, 2, 3, 4, 5] # Ignore intercept and main effects of population
biggest_p_feature = coeftable(model_CV).cols[4][Not(ignore_feature_idx)] |> maximum
feature_name = coeftable(model_CV).rownms[Not(ignore_feature_idx)][findfirst(==(biggest_p_feature), coeftable(model_CV).cols[4][Not(ignore_feature_idx)])]
println("Feature with highest p-value (least significant): $(feature_name) with p-value = $(biggest_p_feature)")

marginal_R2_CV = calculate_marginal_R2(model_CV)
conditional_R2_CV = calculate_conditional_R2(model_CV)

null_model_CV = fit_lmm(df_filled_T2DM, @formula(CV ~ 1 + (1|ID)); REML = false)
σ_full = VarCorr(model_CV).s^2
σ_null = VarCorr(null_model_CV).s^2
explained_within_variance = 100 * (σ_null - σ_full) / σ_null
println("Explained within-participant variance by CV model: $(round(explained_within_variance, digits=1))%")

yhat = predict(model_CV)
residuals = df_filled_T2DM[!, :CV] .- yhat
variance_residuals = var(residuals)

yhat_null = predict(null_model_CV)
residuals_null = df_filled_T2DM[!, :CV] .- yhat_null
variance_residuals_null = var(residuals_null)
explained_within_variance_alternative = 100 * (variance_residuals_null - variance_residuals) / variance_residuals_null

deviance_for_comparison = 2739.85
LLR = abs(deviance(model_CV) - deviance_for_comparison)
df = 1
p_value = 1 - cdf(Chisq(df), LLR) 
println("Likelihood Ratio Test p-value for CV model vs null model: ", p_value)

samp = fit_lmm_bootstrap(df_filled_T2DM, formula_str, n_bootstrap=1000)
tbl = samp.tbl
results_table = Table(shortestcovint(samp, 0.95))
singularity_percentage = 100*count(issingular(samp))/length(samp)

#Create a forest plot of the fixed effects
using Printf
function plot_forest_fixed_effects(
    model::MixedModels.MixedModel;
    title::String="Fixed Effects Estimates",
    xlabel_base::String="Coefficients",
    conf_level::Float64=0.95,
    param_labels::Vector{String}=String[],
    figsize::Tuple{Int,Int}=(900, 500),
    show_reference_line::Bool=true,
    show_values::Bool=true,
    color_significant::Symbol=:black,
    color_nonsignificant::Symbol=:gray60,
    color_mapping::Dict{String, RGB{Float64}}=Dict(),
    ignore_intercept::Bool=false,
    transform_function::Function = identity,
    transform_coefficients::Bool = false
)
    # Extract coefficients and confidence intervals
    fe = copy(fixef(model))
    se = copy(stderror(model))
    param_names = copy(coefnames(model))
    estimates = fe
    std_errors = se
    
    # Calculate confidence intervals
    z = quantile(Normal(), 1 - (1 - conf_level) / 2)
    lower_ci = estimates .- z .* std_errors
    upper_ci = estimates .+ z .* std_errors

    # Apply transform function if provided
    if transform_coefficients
        intercept_index = findfirst(==("(Intercept)"), param_names)
        intercept_value = estimates[intercept_index]
        estimates[intercept_index] = transform_function(intercept_value)
        estimates[Not(intercept_index)] = transform_function.(intercept_value .+ estimates[Not(intercept_index)]) .- transform_function.(intercept_value)
        lower_ci[Not(intercept_index)] = transform_function.(intercept_value .+ lower_ci[Not(intercept_index)]) .- transform_function.(intercept_value)
        upper_ci[Not(intercept_index)] = transform_function.(intercept_value .+ upper_ci[Not(intercept_index)]) .- transform_function.(intercept_value)
    end

    # Optionally ignore intercept
    if ignore_intercept
        intercept_index = findfirst(==("(Intercept)"), param_names)
        if intercept_index !== nothing
            param_names = param_names[Not(intercept_index)]
            estimates = estimates[Not(intercept_index)]
            lower_ci = lower_ci[Not(intercept_index)]
            upper_ci = upper_ci[Not(intercept_index)]
            param_labels = isempty(param_labels) ? String[] : param_labels[Not(intercept_index)]
        end
    end
    
    # Use custom labels if provided, otherwise use parameter names
    labels = isempty(param_labels) ? string.(param_names) : param_labels
    
    # Reverse order so first parameter is at top
    n_params = length(param_names)
    y_positions = collect(n_params:-1:1)
    
    # Create figure with better layout
    fig = Figure(size=figsize, backgroundcolor=:white)
    
    # Main axis for the forest plot
    ax = Axis(
        fig[1, 1],
        xlabel= xlabel_base * " ($(Int(conf_level*100))% CI)",
        ylabel="",
        title=title,
        titlesize=18,
        xlabelsize=14,
        ylabelsize=14,
        yticks=(y_positions, labels),
        yticklabelsize=12,
        xticklabelsize=11,
        leftspinevisible=true,
        rightspinevisible=false,
        topspinevisible=false,
        xgridvisible=true,
        xgridstyle=:dash,
        xgridcolor=(:gray, 0.2),
        ygridvisible=false
    )
    
    # Add subtle horizontal lines for readability
    for (i, y_pos) in enumerate(y_positions)
        if i % 2 == 0
            band!(ax, [-100, 100], [y_pos - 0.4, y_pos - 0.4], 
                  [y_pos + 0.4, y_pos + 0.4],
                  color=(:gray, 0.05))
        end
    end
    xlims!(ax, minimum(lower_ci) - abs(0.1 * minimum(lower_ci)), maximum(upper_ci) + abs(0.1 * maximum(upper_ci)))
    
    # Add reference line at zero
    if show_reference_line
        vlines!(ax, [0], color=:black, linewidth=1.5, linestyle=:dash)
    end
    
    # Plot confidence intervals and point estimates
    for i in 1:n_params
        y_pos = y_positions[i]
        est = estimates[i]
        lower = lower_ci[i]
        upper = upper_ci[i]
        
        # Determine if significant (CI doesn't cross zero)
        is_significant = (lower > 0 && upper > 0) || (upper < 0 && lower < 0)
        point_color = is_significant ? color_significant : color_nonsignificant

        if isempty(color_mapping)
            internal_point_color = RGB(1.0, 1.0, 1.0)
        else
            if is_significant
                internal_point_color = haskey(color_mapping, string(param_names[i])) ? color_mapping[string(param_names[i])] : RGB(1.0, 1.0, 1.0)
            else
                internal_point_color = haskey(color_mapping, string(param_names[i])) ? RGBA(color_mapping[string(param_names[i])].r, color_mapping[string(param_names[i])].g, color_mapping[string(param_names[i])].b, 0.3) : RGB(1.0, 1.0, 1.0)
            end
        end
        
        # Plot CI line
        lines!(
            ax,
            [lower, upper],
            [y_pos, y_pos],
            color=point_color,
            linewidth=3
        )
        
        # Add caps to CI
        for x_val in [lower, upper]
            lines!(
                ax,
                [x_val, x_val],
                [y_pos - 0.15, y_pos + 0.15],
                color=point_color,
                linewidth=3
            )
        end
        
        # Plot point estimate
        scatter!(
            ax,
            [est],
            [y_pos],
            color=internal_point_color,
            strokecolor=point_color,
            strokewidth=2,
            markersize=12,
            marker=:diamond
        )
    end

    legend_labels = ["Health & Anthropometric","Averaged Lifestyle","Daily Lifestyle"]
    legend_elements = [PolyElement(marker=:diamond, color=colors[1]), PolyElement(marker=:diamond, color=colors[3]), PolyElement(marker=:diamond, color=colors[4])]

    Legend(fig[1, 2], legend_elements, legend_labels, "Domain Type", orientation=:vertical, titlealign=:center, titlefontsize=12, labelsize=11)
    
    # Add text annotations with values if requested
    if show_values
        ax_text = Axis(
            fig[1, 3],
            ylabel="",
            xlabel="Estimate [95% CI]",
            xlabelsize=12,
            yticks=(y_positions, fill("", n_params)),
            leftspinevisible=false,
            rightspinevisible=false,
            topspinevisible=false,
            bottomspinevisible=false,
            xticksvisible=false,
            xticklabelsvisible=false,
            yticksvisible=false,
            yticklabelsvisible=false,
            ygridvisible=false,
            xgridvisible=false,
            width=200
        )
        
        xlims!(ax_text, 0, 1)
        
        for i in 1:n_params
            y_pos = y_positions[i]
            est = estimates[i]
            lower = lower_ci[i]
            upper = upper_ci[i]
            
            text_str = @sprintf("%.2f [%.2f, %.2f]", est, lower, upper)
            
            text!(
                ax_text,
                0.1,
                y_pos,
                text=text_str,
                align=(:left, :center),
                fontsize=11,
                color=:black
            )
        end
    end
    
    # Adjust layout
    if show_values
        colsize!(fig.layout, 1, Relative(0.65))
        colsize!(fig.layout, 2, Relative(0.35))
    end
    
    return fig
end


param_labels_CV = ["(Intercept)", "Treatment (Insulin vs No Insulin)", "Age", "Sex (Male vs Female)", "HOMAIR", "mean_Fiber", "mean_Number_Positive", "mean_Insulin_Dose_Short", "deviation_Carbs", "deviation_Steps_lag_1",
 "BMI (No Insulin)", "BMI (Insulin)"]
color_mapping_CV = Dict("Treatment: 3" => colors[1], "Age" => colors[1], "Sex: Male" => colors[1], "HOMAIR" => colors[1], "mean_Fiber" => colors[3], "mean_Number_Positive" => colors[3], 
 "mean_Insulin_Dose_Short" => colors[3], "deviation_Carbs" => colors[4], "deviation_Steps_lag_1" => colors[4], "BMI & Treatment: 2" => colors[1], "BMI & Treatment: 3" => colors[2])
fig_forest = plot_forest_fixed_effects(model_CV, 
title = "Fixed Effects for CV Model (95% CI)", 
conf_level = 0.95, 
param_labels = param_labels_CV,
ignore_intercept = true,
transform_coefficients = false,
color_mapping = color_mapping_CV,
show_values = true) 
display(fig_forest)
save(joinpath(folder_visualizations, "forest_plot_fixed_effects_CV_model.svg"), fig_forest)


###################### Model for Mean ####################
df_filled_T2DM_test = copy(df_filled_T2DM)
deleteat!(df_filled_T2DM_test, findall(df_filled_T2DM_test[!,:HOMAB] .> 2.0)) #Remove rows
deleteat!(df_filled_T2DM_test, findall(df_filled_T2DM_test[!,:IDU] .> 0.0)) #Remove rows
distribution_features(df_filled_T2DM_test, [:FC, :HOMAIR])
distribution_features(df_filled_T2DM_test, [:CPI, :HOMAB])
distribution_features(df_filled_T2DM_test, [:CPI, :FC])
distribution_features(df_filled_T2DM_test, [:CPI, :IDU])

model_Mean = fit_lmm(df_filled_T2DM, @formula(Mean_boxcox ~ 1 + Treatment + BMI + Age + Sex + CPI + HOMAIR
+ mean_Fiber + mean_Number_Positive
+ deviation_Carbs + deviation_Fiber
+ deviation_Steps_lag_1
+ (1|ID)); REML = false, contrast_coding = Dict(:Treatment => DummyCoding()))

println("AIC: ", aic(model_Mean))

ignore_feature_idx = [1, 2, 3, 4, 5]; # Ignore intercept and main effects of population
biggest_p_feature = coeftable(model_Mean).cols[4][Not(ignore_feature_idx)] |> maximum
feature_name = coeftable(model_Mean).rownms[Not(ignore_feature_idx)][findfirst(==(biggest_p_feature), coeftable(model_Mean).cols[4][Not(ignore_feature_idx)])]
println("Feature with highest p-value (least significant): $(feature_name) with p-value = $(biggest_p_feature)")


marginal_R2_mean = calculate_marginal_R2(model_Mean)
conditional_R2_mean = calculate_conditional_R2(model_Mean)

null_model_Mean = fit_lmm(df_filled_T2DM, @formula(Mean_boxcox ~ 1 + (1|ID)); REML = false)
σ_full = VarCorr(model_Mean).s^2
σ_null = VarCorr(null_model_Mean).s^2
explained_within_variance = 100 * (σ_null - σ_full) / σ_null
println("Explained within-participant variance by Mean model: $(round(explained_within_variance, digits=1))%")


yhat = predict(model_Mean)
inverse_yhat = inverse_BoxCox_transform.(yhat, lambda_mean)
residuals = df_filled_T2DM[!, :Mean] .- inverse_yhat
variance_residuals = var(residuals)

yhat_null = predict(null_model_Mean)
inverse_yhat_null = inverse_BoxCox_transform.(yhat_null, lambda_mean)
residuals_null = df_filled_T2DM[!, :Mean] .- inverse_yhat_null
variance_residuals_null = var(residuals_null)
explained_within_variance_alternative = 100 * (variance_residuals_null - variance_residuals) / variance_residuals_null


deviance_for_comparison = -4255.499
LLR = abs(deviance(model_Mean) - deviance_for_comparison)
df = 1
p_value = 1 - cdf(Chisq(df), LLR) 
println("Likelihood Ratio Test p-value for Mean model vs null model: ", p_value)


param_labels_Mean = ["(Intercept)", "Treatment (Insulin vs No Insulin)", "BMI", "Age", "Sex (Male vs Female)", "HOMAIR", "CPI", "mean_Fiber", "mean_Number_Positive",
"deviation_Carbs", "deviation_Fiber", "deviation_Steps_lag_1"]
color_mapping_mean = Dict("Treatment: 3" => colors[1], "BMI" => colors[1], "Age" => colors[1], "Sex: Male" => colors[1], "HOMAIR" => colors[1], "CPI" => colors[1], "mean_Fiber" => colors[3], "mean_Number_Positive" => colors[3], 
"deviation_Carbs" => colors[4], "deviation_Fiber" => colors[4], "deviation_Steps_lag_1" => colors[4])
fig_forest_Mean = plot_forest_fixed_effects(model_Mean, 
title = "Fixed Effects for Mean Model (95% CI)",
conf_level = 0.95,
param_labels = param_labels_Mean,
ignore_intercept = true,
xlabel_base = "Change in Mean for 1 SD Change in Predictor",
transform_function = (x) -> inverse_BoxCox_transform(x, lambda_mean), # Back-transform from Box-Cox
transform_coefficients = true,
color_mapping = color_mapping_mean,
show_values = true)
display(fig_forest_Mean)
save(joinpath(folder_visualizations, "forest_plot_fixed_effects_Mean_model.svg"), fig_forest_Mean)





###################### Model for SD ####################


model_SD = fit_lmm(df_filled_T2DM, @formula(SD_boxcox ~ 1 + Treatment + BMI + Age + Sex + CPI
+ mean_Fiber + mean_Insulin_Dose_Short
+ deviation_Carbs
+ (1|ID)); REML = false, contrast_coding = Dict(:Treatment => DummyCoding()))
println("AIC: ", aic(model_SD))

ignore_feature_idx = [1, 2, 3, 4, 5]; # Ignore intercept and main effects of population
biggest_p_feature = coeftable(model_SD).cols[4][Not(ignore_feature_idx)] |> maximum
feature_name = coeftable(model_SD).rownms[Not(ignore_feature_idx)][findfirst(==(biggest_p_feature), coeftable(model_SD).cols[4][Not(ignore_feature_idx)])]
println("Feature with highest p-value (least significant): $(feature_name) with p-value = $(biggest_p_feature)")


marginal_R2_SD = calculate_marginal_R2(model_SD)
conditional_R2_SD = calculate_conditional_R2(model_SD)

null_model_SD = fit_lmm(df_filled_T2DM, @formula(SD_boxcox ~ 1 + (1|ID)); REML = false)
σ_full = VarCorr(model_SD).s^2
σ_null = VarCorr(null_model_SD).s^2
explained_within_variance = 100 * (σ_null - σ_full) / σ_null
println("Explained within-participant variance by SD model: $(round(explained_within_variance, digits=1))%")

yhat = predict(model_SD)
inverse_yhat = inverse_BoxCox_transform.(yhat, lambda_SD)
residuals = df_filled_T2DM[!, :SD] .- inverse_yhat
variance_residuals = var(residuals)

yhat_null = predict(null_model_SD)
inverse_yhat_null = inverse_BoxCox_transform.(yhat_null, lambda_SD)
residuals_null = df_filled_T2DM[!, :SD] .- inverse_yhat_null
variance_residuals_null = var(residuals_null)
explained_within_variance_alternative = 100 * (variance_residuals_null - variance_residuals) / variance_residuals_null


param_labels_SD = ["(Intercept)", "Treatment (Insulin vs No Insulin)", "BMI", "Age", "Sex (Male vs Female)", "CPI", "mean_Fiber", "mean_Insulin_Dose_Short", "deviation_Carbs"]
color_mapping_SD = Dict("Treatment: 3" => colors[1], "BMI" => colors[1], "Age" => colors[1], "Sex: Male" => colors[1], "CPI" => colors[1], "mean_Fiber" => colors[3], "mean_Insulin_Dose_Short" => colors[3], "deviation_Carbs" => colors[4])
fig_forest_SD = plot_forest_fixed_effects(model_SD,
title = "Fixed Effects for SD Model (95% CI)",
conf_level = 0.95,
param_labels = param_labels_SD,
ignore_intercept = true,
xlabel_base = "Change in SD for 1 SD Change in Predictor",
transform_function = (x) -> inverse_BoxCox_transform(x, lambda_SD), # Back-transform from Box-Cox
transform_coefficients = true,
color_mapping = color_mapping_SD,
show_values = true)
save(joinpath(folder_visualizations, "forest_plot_fixed_effects_SD_model.svg"), fig_forest_SD)



###################### Model for MAGE ####################
model_MAGE = fit_lmm(df_filled_T2DM, @formula(MAGE_boxcox ~ 1 + Treatment + BMI + Age + Sex + CPI
+ mean_Fiber
+ deviation_Carbs + deviation_Carbs&CPI
+ (1|ID)); REML = false, contrast_coding = Dict(:Treatment => DummyCoding()))
println("AIC: ", aic(model_MAGE))
println("BIC: ", bic(model_MAGE))

ignore_feature_idx = [1, 2, 3, 4, 5]; # Ignore intercept and main effects of population
biggest_p_feature = StatsBase.coeftable(model_MAGE).cols[4][Not(ignore_feature_idx)] |> maximum
feature_name = StatsBase.coeftable(model_MAGE).rownms[Not(ignore_feature_idx)][findfirst(==(biggest_p_feature), StatsBase.coeftable(model_MAGE).cols[4][Not(ignore_feature_idx)])]
println("Feature with highest p-value (least significant): $(feature_name) with p-value = $(biggest_p_feature)")


marginal_R2_MAGE = calculate_marginal_R2(model_MAGE)
adjusted_marginal_R2_MAGE = (1 - (1 - (marginal_R2_MAGE/100)) * ((nrow(df_filled_T2DM) - 1) / (nrow(df_filled_T2DM) - length(fixef(model_MAGE)) - 1)))*100
conditional_R2_MAGE = calculate_conditional_R2(model_MAGE)

null_model_MAGE = fit_lmm(df_filled_T2DM, @formula(MAGE_boxcox ~ 1 + (1|ID)); REML = false)
σ_full = VarCorr(model_MAGE).s^2
σ_null = VarCorr(null_model_MAGE).s^2
explained_within_variance = 100 * (σ_null - σ_full) / σ_null
println("Explained within-participant variance by MAGE model: $(round(explained_within_variance, digits=1))%")

param_labels_MAGE = ["(Intercept)", "Treatment (Insulin vs No Insulin)", "BMI", "Age", "Sex (Male vs Female)", "CPI", "mean_Fiber", "deviation_Carbs", "deviation_Carbs & CPI"]
color_mapping_MAGE = Dict("Treatment: 3" => colors[1], "BMI" => colors[1], "Age" => colors[1], "Sex: Male" => colors[1], "CPI" => colors[1], "mean_Fiber" => colors[3], "deviation_Carbs" => colors[4], "deviation_Carbs & CPI" => colors[4])
fig_forest_MAGE = plot_forest_fixed_effects(model_MAGE,
title = "Fixed Effects for MAGE Model (95% CI)",
conf_level = 0.95,
param_labels = param_labels_MAGE,
ignore_intercept = true,
xlabel_base = "Change in MAGE for 1 SD Change in Predictor",
transform_function = (x) -> inverse_BoxCox_transform(x, lambda_MAGE), # Back-transform from Box-Cox
transform_coefficients = true,
color_mapping = color_mapping_MAGE,
show_values = true)
save(joinpath(folder_visualizations, "forest_plot_fixed_effects_MAGE_model.svg"), fig_forest_MAGE)

##################### Experiment 3: Assocition of Significant Patient-Health features with lifestyle features ##########################
function heatmap_correlation(data::DataFrame, features_x::Vector{Symbol}, features_y::Vector{Symbol}, 
    cor_function::Function=cor;
    title::String="", xlabels=[], ylabels=[]
    )
    """Create a heatmap of correlations between two sets of features in the DataFrame.
    Args:    - data: Input DataFrame containing the data.
    - features_x: A vector of Symbols representing the first set of features (e.g., patient-health features).
    - features_y: A vector of Symbols representing the second set of features (e.g., lifestyle features).
    - cor_function: A function to compute the correlation (default is Pearson's correlation using `cor`).
    - title: Title for the heatmap plot (default is an empty string).
    - xlabels: Optional vector of strings for x-axis labels (default is empty, which uses feature names).
    - ylabels: Optional vector of strings for y-axis labels (default is empty, which uses feature names).
    Returns:    - A heatmap plot showing the correlations between the two sets of features, with correlation values annotated.
    """
    correlation_matrix = Matrix{Float64}(undef, length(features_x), length(features_y))
    
    for (i, feature_x) in enumerate(features_x)
        for (j, feature_y) in enumerate(features_y)
            correlation_matrix[i, j] = cor_function(data[!, feature_x], data[!, feature_y])
        end
    end
    
    #create a colormap using previously used colors
    xlabels_used = isempty(xlabels) ? string.(features_x) : xlabels
    ylabels_used = isempty(ylabels) ? string.(features_y) : ylabels
    CairoMakie.set_theme!(font = "Arial")
    colormap = cgrad([colors[4], :white, colors[1]])
    fig = Figure(size=(1000, 800), font = "Arial", backgroundcolor=:white, fontsize=18, titlealign=:center)
    ax = Axis(fig[1, 1], title=title, xlabel="", ylabel="", xticks = (1:length(features_x), xlabels_used), yticks=(1:length(features_y), ylabels_used))
    heatmap!(ax, 1:length(features_x), 1:length(features_y), correlation_matrix, colormap=colormap, colorrange=(-1, 1))
    
    # Add correlation values as text
    for i in 1:length(features_x)
        for j in 1:length(features_y)
            text!(
                ax,
                i,
                j,
                text= @sprintf("%.2f", correlation_matrix[i, j]),
                align=(:center, :center),
                fontsize=16,
                font = "Arial",
                color=RGB(0, 0, 0)
            )
        end
    end
    
    
    #Add a colorbar
    Colorbar(fig[1, 2], width = 20, label="Correlation", ticks=[-1, -0.5, 0, 0.5, 1], ticklabelsize=10, 
    colormap=colormap, colorrange=(-1, 1))
    
    return fig
end

df_filled_T2DM_NonInsulin = df_filled_T2DM[df_filled_T2DM[!,:Treatment] .== 2, :]
df_filled_T2DM_Insulin = df_filled_T2DM[df_filled_T2DM[!,:Treatment] .== 3, :]

#Get median and IQR for each feature in the two groups
function get_group_stats(data::DataFrame, group_col::Symbol, features::Vector{Symbol}; total_function::Function=median)
    group_stats = OrderedDict()
    for feature in features
        group_level = combine(groupby(data, group_col), feature => median => :median, feature => (x -> quantile(x, 0.25)) => :q25, feature => (x -> quantile(x, 0.75)) => :q75)
        #Compute IQR
        median_total = total_function(group_level[!, :median])
        IQR_total = quantile(data[!, feature], 0.75) - quantile(data[!, feature], 0.25)
        group_stats[feature] = (median = median_total, IQR = IQR_total)
    end
    return group_stats
end


#=
#Get median and IQR for each feature in the two groups
df_filled_T2DM_NonInsulin[:,:FI] *= 6.0 
df_filled_T2DM_Insulin[:,:FI] *= 6.0
input_data = df_filled_T2DM_Insulin
group_stats_NonInsulin = get_group_stats(input_data, :ID, [:BMI, :Age, :HbA1c, :Resting_HR, :Duration_DM, :FG, :FI, :FC, :HOMAIR, :HOMAB, :CPI, :TDID, :Mean, :SD, :CV, :MAGE, 
:In_Range_70_180, :Calories, :Carbs, :Fat, :Protein, :Insulin_Dose, :Insulin_Dose_Long, :Insulin_Dose_Short, :Steps, :Number_Positive])
group_stats_NonInsulin_Med = get_group_stats(input_data, :ID, [:Metformin, :SGLT2, :GLP1, :SU], total_function = x -> sum(x .> 0))
num_males = length(unique(input_data[input_data[!, :Sex] .== "Male", :ID]))
HbA1c_formula = (x) -> (0.09148 * x) + 2.152
HbA1c_stats_percentage_median = HbA1c_formula(group_stats_NonInsulin[:HbA1c].median) #Convert from mmol/mol to %
HbA1c_stats_percentage_IQR = HbA1c_formula(group_stats_NonInsulin[:HbA1c].IQR) #Convert from mmol/mol to %
=#



CairoMakie.activate!(type = "svg") # Use CairoMakie for better SVG support
fig_heatmap2 = heatmap_correlation(df_filled_T2DM_NonInsulin, [:HOMAIR_normal, :CPI_normal], 
[:mean_Calories, :mean_Carbs, :mean_Fat, :mean_Protein, :mean_Steps, :mean_Number_Positive, :BMI, :BW, :Age, :Duration_DM, :HbA1c, :HR], 
cor, title="Insulin-Naïve Patients (N=$(length(unique(df_filled_T2DM_NonInsulin[!,:ID]))))", xlabels = ["HOMAIR", "CPI"])
save(joinpath(folder_visualizations, "correlation_heatmap_Treatment2.pdf"), fig_heatmap2, pt_per_unit=1)

fig_heatmap3 = heatmap_correlation(df_filled_T2DM_Insulin, [:HOMAIR_normal, :CPI_normal], 
[:mean_Calories, :mean_Carbs, :mean_Fat, :mean_Protein, :mean_Steps, :mean_Number_Positive, :mean_Insulin_Dose_Short, :mean_Insulin_Dose_Long, :BMI, :BW, :Age, :Duration_DM, :HbA1c, :TDID, :HR], 
cor, title="Insulin-Treated Patients (N=$(length(unique(df_filled_T2DM_Insulin[!,:ID]))))", xlabels = ["HOMAIR", "CPI"])
save(joinpath(folder_visualizations, "correlation_heatmap_Treatment3.pdf"), fig_heatmap3, pt_per_unit=1)

fig_heatmap_metrics = heatmap_correlation(df_filled_T2DM, [:Mean, :SD, :CV, :MAGE, :HbA1c], 
[:Mean, :SD, :CV, :MAGE, :HbA1c], cor, title="Correlation Glucose Metrics (N=$(length(unique(df_filled_T2DM[!,:ID]))))", xlabels = ["Mean", "SD", "CV", "MAGE", "HbA1c"], ylabels = ["Mean", "SD", "CV", "MAGE", "HbA1c"])
save(joinpath(folder_visualizations, "correlation_heatmap_glucose_metrics.png"), fig_heatmap_metrics, dpi=450)

distribution_features(df_filled_T2DM, [:FI, :FC])
distribution_features(df_filled_T2DM, [:HOMAIR, :CPI])
distribution_features(df_filled_T2DM, [:HOMAIR_normal, :CPI_normal])
distribution_features(df_filled_T2DM, [:HOMAIR_normal])
distribution_features(df_filled_T2DM, [:CPI_normal])

distribution_response_var(df_filled_T2DM, :HOMAIR_normal) #Normality rejected
distribution_response_var(df_filled_T2DM, :CPI_normal) #Normality rejected

result_Boxcox_HOMAIR = Optimize_BoxCox_lambda(Float64.(df_filled_T2DM[.!ismissing.(df_filled_T2DM[:,:HOMAIR_normal]), :HOMAIR_normal]))
lambda_HOMAIR = result_Boxcox_HOMAIR.lambda

df_filled_T2DM[:,:HOMAIR_boxcox] = BoxCox_transform(Float64.(df_filled_T2DM[!, :HOMAIR_normal]), lambda_HOMAIR)
distribution_response_var(df_filled_T2DM, :HOMAIR_boxcox) #Normality accepted

result_Boxcox_CPI = Optimize_BoxCox_lambda(Float64.(df_filled_T2DM[.!ismissing.(df_filled_T2DM[:,:CPI_normal]), :CPI_normal]))
lambda_CPI = result_Boxcox_CPI.lambda
df_filled_T2DM[:,:CPI_boxcox] = BoxCox_transform(Float64.(df_filled_T2DM[!, :CPI_normal]), lambda_CPI)
distribution_response_var(df_filled_T2DM, :CPI_boxcox) #Normality rejected, but improved compared to original CPI_normal


function fit_lm_model(data::DataFrame, formula::FormulaTerm; kwargs...)
    """Fit a linear regression model using the provided formula and data.
    Args:
        data: A DataFrame containing the data to fit the model on.
        formula: A FormulaTerm specifying the model formula (e.g., @formula(y ~ x1 + x2)).
    Returns:
        A fitted linear model object containing the results of the regression.
    """
    model = GLM.lm(formula, data; kwargs...)
    return model
end

function plot_forest_fixed_effects(
    model::StatsModels.RegressionModel;
    title::String="Fixed Effects Estimates",
    xlabel_base::String="Coefficients",
    conf_level::Float64=0.95,
    param_labels::Vector{String}=String[],
    figsize::Tuple{Int,Int}=(900, 500),
    show_reference_line::Bool=true,
    show_values::Bool=true,
    color_significant::Symbol=:black,
    color_nonsignificant::Symbol=:gray60,
    color_mapping::Dict{String, RGB{Float64}}=Dict(),
    ignore_intercept::Bool=false,
    transform_function::Function = identity,
    transform_coefficients::Bool = false
)
    # Extract coefficients and confidence intervals
    fe = copy(coef(model))
    se = copy(stderror(model))
    param_names = copy(coefnames(model))
    estimates = fe
    std_errors = se
    
    # Calculate confidence intervals
    z = quantile(Normal(), 1 - (1 - conf_level) / 2)
    lower_ci = estimates .- z .* std_errors
    upper_ci = estimates .+ z .* std_errors

    # Apply transform function if provided
    if transform_coefficients
        intercept_index = findfirst(==("(Intercept)"), param_names)
        intercept_value = estimates[intercept_index]
        estimates[intercept_index] = transform_function(intercept_value)
        estimates[Not(intercept_index)] = transform_function.(intercept_value .+ estimates[Not(intercept_index)]) .- transform_function.(intercept_value)
        lower_ci[Not(intercept_index)] = transform_function.(intercept_value .+ lower_ci[Not(intercept_index)]) .- transform_function.(intercept_value)
        upper_ci[Not(intercept_index)] = transform_function.(intercept_value .+ upper_ci[Not(intercept_index)]) .- transform_function.(intercept_value)
    end

    # Optionally ignore intercept
    if ignore_intercept
        intercept_index = findfirst(==("(Intercept)"), param_names)
        if intercept_index !== nothing
            param_names = param_names[Not(intercept_index)]
            estimates = estimates[Not(intercept_index)]
            lower_ci = lower_ci[Not(intercept_index)]
            upper_ci = upper_ci[Not(intercept_index)]
            param_labels = isempty(param_labels) ? String[] : param_labels[Not(intercept_index)]
        end
    end
    
    # Use custom labels if provided, otherwise use parameter names
    labels = isempty(param_labels) ? string.(param_names) : param_labels
    
    # Reverse order so first parameter is at top
    n_params = length(param_names)
    y_positions = collect(n_params:-1:1)
    
    # Create figure with better layout
    fig = Figure(size=figsize, backgroundcolor=:white)
    
    # Main axis for the forest plot
    ax = Axis(
        fig[1, 1],
        xlabel= xlabel_base * " ($(Int(conf_level*100))% CI)",
        ylabel="",
        title=title,
        titlesize=18,
        xlabelsize=14,
        ylabelsize=14,
        yticks=(y_positions, labels),
        yticklabelsize=12,
        xticklabelsize=11,
        leftspinevisible=true,
        rightspinevisible=false,
        topspinevisible=false,
        xgridvisible=true,
        xgridstyle=:dash,
        xgridcolor=(:gray, 0.2),
        ygridvisible=false
    )
    
    # Add subtle horizontal lines for readability
    for (i, y_pos) in enumerate(y_positions)
        if i % 2 == 0
            band!(ax, [-100, 100], [y_pos - 0.4, y_pos - 0.4], 
                  [y_pos + 0.4, y_pos + 0.4],
                  color=(:gray, 0.05))
        end
    end
    xlims!(ax, minimum(lower_ci) - abs(0.1 * minimum(lower_ci)), maximum(upper_ci) + abs(0.1 * maximum(upper_ci)))
    
    # Add reference line at zero
    if show_reference_line
        vlines!(ax, [0], color=:black, linewidth=1.5, linestyle=:dash)
    end
    
    # Plot confidence intervals and point estimates
    for i in 1:n_params
        y_pos = y_positions[i]
        est = estimates[i]
        lower = lower_ci[i]
        upper = upper_ci[i]
        
        # Determine if significant (CI doesn't cross zero)
        is_significant = (lower > 0 && upper > 0) || (upper < 0 && lower < 0)
        point_color = is_significant ? color_significant : color_nonsignificant

        if isempty(color_mapping)
            internal_point_color = RGB(1.0, 1.0, 1.0)
        else
            if is_significant
                internal_point_color = haskey(color_mapping, string(param_names[i])) ? color_mapping[string(param_names[i])] : RGB(1.0, 1.0, 1.0)
            else
                internal_point_color = haskey(color_mapping, string(param_names[i])) ? RGBA(color_mapping[string(param_names[i])].r, color_mapping[string(param_names[i])].g, color_mapping[string(param_names[i])].b, 0.3) : RGB(1.0, 1.0, 1.0)
            end
        end
        
        # Plot CI line
        lines!(
            ax,
            [lower, upper],
            [y_pos, y_pos],
            color=point_color,
            linewidth=3
        )
        
        # Add caps to CI
        for x_val in [lower, upper]
            lines!(
                ax,
                [x_val, x_val],
                [y_pos - 0.15, y_pos + 0.15],
                color=point_color,
                linewidth=3
            )
        end
        
        # Plot point estimate
        scatter!(
            ax,
            [est],
            [y_pos],
            color=internal_point_color,
            strokecolor=point_color,
            strokewidth=2,
            markersize=12,
            marker=:diamond
        )
    end

    legend_labels = ["Health & Anthropometric","Averaged Lifestyle"]
    legend_elements = [PolyElement(marker=:diamond, color=colors[1]), PolyElement(marker=:diamond, color=colors[3])]
    Legend(fig[1, 2], legend_elements, legend_labels, "Feature Type", orientation=:vertical, titlealign=:center, titlefontsize=12, labelsize=11)
    
    # Add text annotations with values if requested
    if show_values
        ax_text = Axis(
            fig[1, 3],
            ylabel="",
            xlabel="Estimate [95% CI]",
            xlabelsize=12,
            yticks=(y_positions, fill("", n_params)),
            leftspinevisible=false,
            rightspinevisible=false,
            topspinevisible=false,
            bottomspinevisible=false,
            xticksvisible=false,
            xticklabelsvisible=false,
            yticksvisible=false,
            yticklabelsvisible=false,
            ygridvisible=false,
            xgridvisible=false,
            width=200
        )
        
        xlims!(ax_text, 0, 1)
        
        for i in 1:n_params
            y_pos = y_positions[i]
            est = estimates[i]
            lower = lower_ci[i]
            upper = upper_ci[i]
            
            text_str = @sprintf("%.2f [%.2f, %.2f]", est, lower, upper)
            
            text!(
                ax_text,
                0.1,
                y_pos,
                text=text_str,
                align=(:left, :center),
                fontsize=11,
                color=:black
            )
        end
    end
    
    # Adjust layout
    if show_values
        colsize!(fig.layout, 1, Relative(0.65))
        colsize!(fig.layout, 2, Relative(0.35))
    end
    
    return fig
end

#HOMA-IR models
df_filled_T2DM_unique = unique(df_filled_T2DM, :ID)
model_HOMAIR = fit_lm_model(df_filled_T2DM_unique, @formula(HOMAIR ~ 1 + Treatment + Age + BMI + Sex + mean_Fat + mean_Calories + mean_Number_Positive
+ mean_Insulin_Dose_Short + mean_Insulin_Dose_Short&mean_Insulin_Dose_Long), contrasts = Dict(:Treatment => DummyCoding(), :Metformin => DummyCoding(), :GLP1 => DummyCoding(), :SGLT2 => DummyCoding(), :SU => DummyCoding()))
println("HOMA-IR Full Model AIC: ", aic(model_HOMAIR))
println("HOMA-IR model BIC: ", bic(model_HOMAIR))
println("HOMA-IR model R²: ", r2(model_HOMAIR))
println("HOMA-IR model Adjusted R²: ", adjr2(model_HOMAIR))

residuals_HOMAIR = predict(model_HOMAIR) .- df_filled_T2DM_unique[!, :HOMAIR]
mean_residuals_HOMAIR = mean(residuals_HOMAIR)
shapiro_test_HOMAIR = ShapiroWilkTest(residuals_HOMAIR)
distribution_response_var(residuals_HOMAIR, :residuals) #Normality rejected

model_CPI = fit_lm_model(df_filled_T2DM_unique, @formula(CPI ~ 1 + Treatment + Age + BMI + Sex + Metformin + Duration_DM + mean_Fat + mean_Calories), 
contrasts = Dict(:Treatment => DummyCoding(), :Metformin => DummyCoding(), :GLP1 => DummyCoding(), :SGLT2 => DummyCoding(), :SU => DummyCoding()))
println("CPI Full Model AIC: ", aic(model_CPI))
println("CPI model BIC: ", bic(model_CPI))
println("CPI model R²: ", r2(model_CPI))
println("CPI model Adjusted R²: ", adjr2(model_CPI))

residuals_CPI = predict(model_CPI) .- df_filled_T2DM_unique[!, :CPI]
mean_residuals_CPI = mean(residuals_CPI)
shapiro_test_CPI = ShapiroWilkTest(residuals_CPI)
distribution_response_var(residuals_CPI, :residuals) #Normality rejected


corr_matrix_HOMAIR = cov2cor(vcov(model_HOMAIR))
corr_matrix_CPI = cov2cor(vcov(model_CPI))


param_labels_HOMAIR = ["(Intercept)", "Treatment (Insulin vs No Insulin)", "Age", "BMI", "Sex (Male vs Female)", "mean_Fat", "mean_Calories", "mean_Number_Positive", "mean_Insulin_Dose_Short", "mean_Insulin_Dose_Short*mean_Insulin_Dose_Long"]
color_mapping_HOMAIR = Dict("Treatment: 3" => colors[1], "BMI" => colors[1], "Sex: Male" => colors[1], "Age" => colors[1], "mean_Calories" => colors[3], "mean_Fat" => colors[3], 
"mean_Number_Positive" => colors[3], "mean_Insulin_Dose_Short" => colors[3], "mean_Insulin_Dose_Short & mean_Insulin_Dose_Long" => colors[3])
fig_forest_HOMAIR = plot_forest_fixed_effects(model_HOMAIR,
title = "Linear Regression Model for HOMA-IR (95% CI)",
conf_level = 0.95,
param_labels = param_labels_HOMAIR,
ignore_intercept = true,
xlabel_base = "Coefficients",
transform_function = identity,
transform_coefficients = false,
color_mapping = color_mapping_HOMAIR,
show_values = true)
display(fig_forest_HOMAIR)
save(joinpath(folder_visualizations, "forest_plot_HOMAIR_model.svg"), fig_forest_HOMAIR)

param_labels_CPI = ["(Intercept)", "Treatment (Insulin vs No Insulin)", "Age", "BMI", "Sex (Male vs Female)", "Metformin", "Duration of Diabetes", "mean_Fat", "mean_Calories"]
color_mapping_CPI = Dict("Treatment: 3" => colors[1], "BMI" => colors[1], "Age" => colors[1], "Duration_DM" => colors[1], "Metformin: 1" => colors[1], "Sex: Male" => colors[1], "mean_Calories" => colors[3], "mean_Fat" => colors[3])
fig_forest_CPI = plot_forest_fixed_effects(model_CPI,
title = "Linear Regression Model for CPI (95% CI)",
conf_level = 0.95,
param_labels = param_labels_CPI,
ignore_intercept = true,
xlabel_base = "Coefficients",
transform_function = identity,
transform_coefficients = false,
color_mapping = color_mapping_CPI,
show_values = true)
save(joinpath(folder_visualizations, "forest_plot_CPI_model.svg"), fig_forest_CPI)


function calculate_marginal_R2(model::MixedModels.MixedModel)
    """Calculate the marginal R² for a mixed-effects model, which represents the proportion of variance explained by the fixed effects alone.
    Args:
        model: A fitted MixedModel object from the MixedModels.jl package.
    Returns:
        marginal_R2: The marginal R² value as a percentage, indicating the proportion of variance explained by the fixed effects.
        Method from https://doi.org/10.1111/j.2041-210x.2012.00261.x
    """
    vc = VarCorr(model)

    random_effects_var = vc.σρ.ID.σ[1]^2
    residual_var = vc.s^2
    fixed_var = var(model.X*fixef(model))
    total_var = random_effects_var + residual_var + fixed_var
    marginal_r2 = 100 * fixed_var / total_var
    return marginal_r2
end

function calculate_conditional_R2(model::MixedModels.MixedModel)
    """Calculate the conditional R² for a mixed-effects model, which represents the proportion of variance explained by both fixed and random effects.
    Args:
        model: A fitted MixedModel object from the MixedModels.jl package.
    Returns:
        conditional_R2: The conditional R² value as a percentage, indicating the proportion of variance explained by both fixed and random effects.
        Method from https://doi.org/10.1111/j.2041-210x.2012.00261.x
    """
    vc = VarCorr(model)

    random_effects_var = vc.σρ.ID.σ[1]^2
    residual_var = vc.s^2
    fixed_var = var(model.X*fixef(model))
    total_var = random_effects_var + residual_var + fixed_var
    conditional_r2 = 100 * (fixed_var + random_effects_var) / total_var
    return conditional_r2
end


function calculate_semi_partial_R2(marginal_R2_reduced, marginal_R2_full)
    return (marginal_R2_full - marginal_R2_reduced)
end

function calculate_inclusive_R2(marginal_R2, structure_coefficient)
    return marginal_R2 * (structure_coefficient^2)
end

function structure_coefficient(model::MixedModels.MixedModel, feature::String)
    param_names = coefnames(model)
    feature_index = findfirst(==(feature), param_names)
    y_predicted = model.X*fixef(model)

    if feature_index === nothing
        feature_indexes = findall(x -> occursin(feature, x), param_names)
        if isempty(feature_indexes)
             println("Feature $(feature) not found in model coefficients.")
            return NaN
        else
            concatenated_feature = model.X[:, feature_indexes]
            #Keep the values with the biggest absolute value for each row
            concatenated_feature = mapslices(x -> x[findmax(abs.(x))[2]], concatenated_feature, dims=2)[:]
            return cor(concatenated_feature, y_predicted)
        end
    end
    
    return cor(model.X[:, feature_index], y_predicted)
end


function calculate_explained_variance_per_feature(model::MixedModels.MixedModel, data::DataFrame, response_var::Symbol, id_var::Symbol, contrasts::Dict{Symbol, DummyCoding}=Dict())
    full_model_formula = deepcopy(model.formula)
    full_marginal_R2 = calculate_marginal_R2(model)

    standard_formula = "$(string(response_var)) ~ 1 + (1|$(string(id_var)))"
    base_formula = eval(Meta.parse("@formula($standard_formula)"))
    base_model = fit_lmm(data, base_formula; REML = false)
    null_marginal_R2 = calculate_marginal_R2(base_model)
    
    semi_partial_R2 = OrderedDict{Symbol, Float64}() #within participant explained variance per feature when substracted from full model
    independent_partial_R2 = OrderedDict{Symbol, Float64}() #within participant explained variance per feature when added to base model
    inclusive_R2_full = OrderedDict{Symbol, Float64}() #between participant explained variance per feature when added to full model
    inclusive_R2 = OrderedDict{Symbol, Float64}() #between participant explained variance per feature when added alone to base model

    features = model.feterm.cnames[Not(1)] # Get fixed effect terms, excluding intercept
    idx_withtreatment = (contains.(features, "&") .&& contains.(features, ":")) # Identify interaction terms that include treatment
    features[idx_withtreatment] .= replace.(features[idx_withtreatment], r" & Treatment: \d" => " & Treatment") # Standardize interaction term names to ensure they are correctly identified as interactions with treatment, regardless of the order of features in the interaction
    #features = features[.!contains.(features, "&") .|| idx_withtreatment] # Filter out interaction terms, only keep main effects (interaction terms are not handled alone)
    features = unique(features) # Remove duplicates that may arise from interactions being listed multiple times

    
    for feature in features
        feature_name = split(string(feature), ":")[1] # Extract feature name before any interaction
        extended_formula_str = "$(string(response_var)) ~ 1 + $(string(feature_name)) + (1|$(string(id_var)))"
        extended_formula = eval(Meta.parse("@formula($extended_formula_str)"))
        extended_model = fit_lmm(data, extended_formula; REML = false, contrast_coding = contrasts)

        marginal_R2_extended = calculate_marginal_R2(extended_model)
        independent_partial_R2[Symbol(feature_name)] = calculate_semi_partial_R2(null_marginal_R2, marginal_R2_extended)
        structure_coeff = structure_coefficient(extended_model, feature)
        inclusive_R2[Symbol(feature_name)] = calculate_inclusive_R2(marginal_R2_extended, structure_coeff)
    end

    #Calculate explained variance as difference in dropping feature from full model
    for feature in features
        feature_name = split(string(feature), ":")[1] # Extract feature name before any interaction

        extended_formula_str = string(deepcopy(full_model_formula))
        extended_formula_str = replace(extended_formula_str, "+ "*feature_name*" +" => "+ 0 +")
        #extended_formula_str = replace(extended_formula_str, "& 0" => "") # Remove interaction terms that become zero
        #extended_formula_str = replace(extended_formula_str, "0 &" => "")
        extended_formula = eval(Meta.parse("@formula($extended_formula_str)"))

        extended_model = fit_lmm(data, extended_formula; REML = false, contrast_coding = contrasts)

        marginal_R2_extended = calculate_marginal_R2(extended_model)
        semi_partial_R2[Symbol(feature_name)] = calculate_semi_partial_R2(marginal_R2_extended, full_marginal_R2)
        structure_coeff = structure_coefficient(model, feature)
        inclusive_R2_full[Symbol(feature_name)] = calculate_inclusive_R2(full_marginal_R2, structure_coeff)
    end
    
    return independent_partial_R2, inclusive_R2, semi_partial_R2, inclusive_R2_full
end

independent_partial_R2_CV, inclusive_R2_CV, semi_partial_R2_CV, inclusive_R2_full_CV = calculate_explained_variance_per_feature(model_CV, df_filled_T2DM, :CV, :ID, Dict(:Treatment => DummyCoding()))
independent_partial_R2_Mean, inclusive_R2_Mean, semi_partial_R2_Mean, inclusive_R2_full_Mean = calculate_explained_variance_per_feature(model_Mean, df_filled_T2DM, :Mean_boxcox, :ID, Dict(:Treatment => DummyCoding()))
independent_partial_R2_SD, inclusive_R2_SD, semi_partial_R2_SD, inclusive_R2_full_SD = calculate_explained_variance_per_feature(model_SD, df_filled_T2DM, :SD_boxcox, :ID, Dict(:Treatment => DummyCoding()))
independent_partial_R2_MAGE, inclusive_R2_MAGE, semi_partial_R2_MAGE, inclusive_R2_full_MAGE = calculate_explained_variance_per_feature(model_MAGE, df_filled_T2DM, :MAGE_boxcox, :ID, Dict(:Treatment => DummyCoding()))


function plot_explained_variance(R2_values::OrderedDict{Symbol, Float64}, title::String, color_daily::RGB{Float64}, color_averaged::RGB{Float64}, color_health::RGB{Float64})
    features = collect(keys(R2_values))
    values = [max(0.0, R2_values[feature]) for feature in features]
    #values[values .< 0.1] .= 0.0

    CairoMakie.activate!(type = "svg") # Use CairoMakie for better SVG support
    fig = Figure(size=(800, 600), backgroundcolor=:white)
    ax = Axis(fig[1, 1], title=title, xlabel="Explained Variance (%)", ylabel="Features", 
        yticks=(1:length(features), reverse(string.(features))), yticklabelsize=12, titlesize=16, xlabelsize=14)
    
    # Add horizontal bars for explained variance
    num_daily = count(contains.(string.(features), "deviation"))
    num_averaged = count(contains.(string.(features), "mean"))
    num_health = length(features) - num_daily - num_averaged

    for i in eachindex(features)
        if contains(string(features[i]), "deviation")
            color_band = color_daily
        elseif contains(string(features[i]), "mean")
            color_band = color_averaged
        else
            color_band = color_health
        end
        level = length(features) - i + 1 # Reverse order for plotting
        band!(ax, [0, values[i]], [level - 0.3, level - 0.3], [level + 0.3, level + 0.3], color=color_band)
    end
    
    # Add legend
    legend_labels = []
    legend_elements = []
    if num_health > 0
        push!(legend_labels, "Health & Anthropometric")
        push!(legend_elements, PolyElement(color=color_health))
    end
    if num_averaged > 0
        push!(legend_labels, "Averaged Lifestyle")
        push!(legend_elements, PolyElement(color=color_averaged))
    end
    if num_daily > 0
        push!(legend_labels, "Daily Lifestyle")
        push!(legend_elements, PolyElement(color=color_daily))
    end

    Legend(fig[1, 2], legend_elements, legend_labels, "Variance Type", orientation=:vertical, titlealign=:center, titlefontsize=12, labelsize=11)

    return fig
end

#Plot results for CV Model
fig_explained_variance_CV = plot_explained_variance(semi_partial_R2_CV, "Semi-Partial R² per Feature for CV", colors[4], colors[3], colors[1])
save(joinpath(folder_visualizations, "explained_variance_semi_partial_CV.svg"), fig_explained_variance_CV)
fig_explained_variance_CV = plot_explained_variance(independent_partial_R2_CV, "Independent Partial R² per Feature for CV", colors[4], colors[3], colors[1])
save(joinpath(folder_visualizations, "explained_variance_independent_partial_CV.svg"), fig_explained_variance_CV)

#Plot results for Mean Model
fig_explained_variance_Mean = plot_explained_variance(semi_partial_R2_Mean, "Semi-Partial R² per Feature for Mean", colors[4], colors[3], colors[1])
save(joinpath(folder_visualizations, "explained_variance_semi_partial_Mean.svg"), fig_explained_variance_Mean)
fig_explained_variance_Mean = plot_explained_variance(independent_partial_R2_Mean, "Independent Partial R² per Feature for Mean", colors[4], colors[3], colors[1])
save(joinpath(folder_visualizations, "explained_variance_independent_partial_Mean.svg"), fig_explained_variance_Mean)

#Plot results for SD Model
fig_explained_variance_SD = plot_explained_variance(semi_partial_R2_SD, "Semi-Partial R² per Feature for SD", colors[4], colors[3], colors[1])
save(joinpath(folder_visualizations, "explained_variance_semi_partial_SD.svg"), fig_explained_variance_SD)
fig_explained_variance_SD = plot_explained_variance(independent_partial_R2_SD, "Independent Partial R² per Feature for SD", colors[4], colors[3], colors[1])
save(joinpath(folder_visualizations, "explained_variance_independent_partial_SD.svg"), fig_explained_variance_SD)

#Plot results for MAGE Model
fig_explained_variance_MAGE = plot_explained_variance(semi_partial_R2_MAGE, "Semi-Partial R² per Feature for MAGE", colors[4], colors[3], colors[1])
save(joinpath(folder_visualizations, "explained_variance_semi_partial_MAGE.svg"), fig_explained_variance_MAGE)
fig_explained_variance_MAGE = plot_explained_variance(independent_partial_R2_MAGE, "Independent Partial R² per Feature for MAGE", colors[4], colors[3], colors[1])
save(joinpath(folder_visualizations, "explained_variance_independent_partial_MAGE.svg"), fig_explained_variance_MAGE)

function calculate_explained_variance_lm(model::RegressionModel, data::DataFrame, response_var::Symbol, contrasts::Dict{Symbol, DummyCoding}=Dict())
    full_model_formula = deepcopy(formula(model))
    full_r2 = 100*r2(model)

    standard_formula = "$(string(response_var)) ~ 1"
    base_formula = eval(Meta.parse("@formula($standard_formula)"))
    base_model = fit_lm_model(data, base_formula; contrasts = contrasts)
    null_r2 = 100*r2(base_model)
    
    semi_partial_R2 = OrderedDict{Symbol, Float64}() # explained variance per feature when substracted from full model
    independent_partial_R2 = OrderedDict{Symbol, Float64}() # explained variance per feature when added to base model

    features = coefnames(model)[Not(1)] # Get coefficient names, excluding intercept
    #features = features[.!contains.(features, "&")] # Filter out interaction terms, only keep main effects (interaction terms are not handled alone)

    
    for feature in features
        feature_name = split(string(feature), ":")[1] # Extract feature name before any interaction
        extended_formula_str = "$(string(response_var)) ~ 1 + $(string(feature_name))"
        extended_formula = eval(Meta.parse("@formula($extended_formula_str)"))
        extended_model = fit_lm_model(data, extended_formula; contrasts = contrasts)

        r2_extended = 100*r2(extended_model)
        independent_partial_R2[Symbol(feature_name)] = calculate_semi_partial_R2(null_r2, r2_extended)
    end

    #Calculate explained variance as difference in dropping feature from full model
    for feature in features
        feature_name = split(string(feature), ":")[1] # Extract feature name before any interaction

        extended_formula_str = string(deepcopy(full_model_formula))
        split_formula = split(extended_formula_str, " + ")
        idx_feature = findfirst(x -> occursin(feature_name, x), split_formula)
        if idx_feature !== nothing
            split_formula[idx_feature] = "0" # Replace the feature with "0" to effectively drop it from the model
        end
        reconstructed_formula_str = join(split_formula, " + ")
        #extended_formula_str = replace(extended_formula_str, feature_name => "0")
        #extended_formula_str = replace(extended_formula_str, "+ "*feature_name*" +" => "+ 0 +")
        #extended_formula_str = replace(extended_formula_str, "& 0" => "") # Remove interaction terms that become zero
        #extended_formula_str = replace(extended_formula_str, "0 &" => "")
        extended_formula = eval(Meta.parse("@formula($reconstructed_formula_str)"))

        extended_model = fit_lm_model(data, extended_formula; contrasts = contrasts)

        semi_partial_R2[Symbol(feature_name)] = calculate_semi_partial_R2(100*r2(extended_model), full_r2)
    end

    return independent_partial_R2, semi_partial_R2
end

#Calculate explained variance for HOMA-IR model
independent_partial_R2_HOMAIR, semi_partial_R2_HOMAIR = calculate_explained_variance_lm(model_HOMAIR, df_filled_T2DM_unique, :HOMAIR, Dict(:Treatment => DummyCoding(), :Metformin => DummyCoding()))
fig_explained_variance_HOMAIR = plot_explained_variance(semi_partial_R2_HOMAIR, "Partial R² per Feature for HOMA-IR", colors[4], colors[3], colors[1])
save(joinpath(folder_visualizations, "explained_variance_semi_partial_HOMAIR.svg"), fig_explained_variance_HOMAIR)
fig_explained_variance_HOMAIR = plot_explained_variance(independent_partial_R2_HOMAIR, "Independent Partial R² per Feature for HOMA-IR", colors[4], colors[3], colors[1])
save(joinpath(folder_visualizations, "explained_variance_independent_partial_HOMAIR.svg"), fig_explained_variance_HOMAIR)

#Calculate explained variance for CPI model
independent_partial_R2_CPI, semi_partial_R2_CPI = calculate_explained_variance_lm(model_CPI, df_filled_T2DM_unique, :CPI, Dict(:Treatment => DummyCoding(), :Metformin => DummyCoding()))
fig_explained_variance_CPI = plot_explained_variance(semi_partial_R2_CPI, "Partial R² per Feature for CPI", colors[4], colors[3], colors[1])
save(joinpath(folder_visualizations, "explained_variance_semi_partial_CPI.svg"), fig_explained_variance_CPI)
fig_explained_variance_CPI = plot_explained_variance(independent_partial_R2_CPI, "Independent Partial R² per Feature for CPI", colors[4], colors[3], colors[1])
save(joinpath(folder_visualizations, "explained_variance_independent_partial_CPI.svg"), fig_explained_variance_CPI)

#Plot the distribution of features by four quantiles of HOMA-IR and CPI
function cut(series::AbstractVector{T}, num_bins::Int; labels::Vector{String}=String[]) where T <: Real
    """Categorize a continuous variable into discrete bins based on quantiles.
    Args:
        series: A vector of continuous values to be categorized.
        num_bins: The number of quantile-based bins to create.
        labels: Optional vector of labels for the bins. If not provided, default labels will be generated.
    Returns:
        A vector of categorical values corresponding to the quantile bins.
    """
    if isempty(labels)
        labels = ["Q$(i)" for i in 1:num_bins]
    elseif length(labels) != num_bins
        error("Length of labels must match the number of bins.")
    end

    quantiles = quantile(series, range(0, 1, length=num_bins+1))
    binned_series = similar(series, String)
    
    for i in 1:num_bins
        lower_bound = quantiles[i]
        upper_bound = quantiles[i+1]
        binned_series[(series .>= lower_bound) .& (series .< upper_bound)] .= labels[i]
    end
    # Include the upper bound in the last bin
    binned_series[series .== quantiles[end]] .= labels[end]

    return binned_series
end

df_filled_T2DM_unique[:, :HOMAIR_quantiles] = cut(df_filled_T2DM_unique.HOMAIR, 3, labels=["HOMA-IR (Q1)", "HOMA-IR (Q2)", "HOMA-IR (Q3)"])
df_filled_T2DM_unique[:, :CPI_quantiles] = cut(df_filled_T2DM_unique.CPI, 3, labels=["CPI (Q1)", "CPI (Q2)", "CPI (Q3)"])
features_to_plot = [:mean_Calories, :mean_Carbs, :mean_Fat, :mean_Protein, :mean_Fiber, :mean_Number_Positive, :mean_Insulin_Dose_Short, :mean_Insulin_Dose_Long]
feature_labels = ["Calories", "Carbs", "Fat", "Protein", "Fiber", "Proportion of\nPositive Glucose\nReadings", "Short-Acting\nInsulin Dose", "Long-Acting\nInsulin Dose"]

fig_HOMAIR_distribution = plot_metric_distribution_by_treatment(df_filled_T2DM_unique, features_to_plot, feature_labels, :HOMAIR_quantiles, 
["HOMA-IR (Q1)", "HOMA-IR (Q2)", "HOMA-IR (Q3)"]; xlabel = "Features", ylabel="Normalized Value", show_points=true, legend_title="HOMA-IR Quantiles", plot_title = "Distribution of Features by HOMA-IR Quantiles", marker_function = median)
save(joinpath(folder_visualizations, "feature_distribution_by_quantiles_HOMAIR.svg"), fig_HOMAIR_distribution)

fig_CPI_distribution = plot_metric_distribution_by_treatment(df_filled_T2DM_unique, features_to_plot, feature_labels, :CPI_quantiles, 
["CPI (Q1)", "CPI (Q2)", "CPI (Q3)"]; xlabel = "Features", ylabel="Normalized Value", show_points=true, legend_title="CPI Quantiles", plot_title = "Distribution of Features by CPI Quantiles", marker_function = median)
save(joinpath(folder_visualizations, "feature_distribution_by_quantiles_CPI.svg"), fig_CPI_distribution)