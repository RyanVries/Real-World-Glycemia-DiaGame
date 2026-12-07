module DataLoader

    using DataFrames, CSV, XLSX, Revise, Dates, StatsBase, Random
    using MAT
    using JLD2

    DATA_PATH = "/path/to/your/data" #Set this to the path where the DiaGame data is stored

    function load_DiaGame_data(patient)
        """Loads the DiaGame data for a given patient and processes it to align the different data sources based on the timestamp of the CGM data. 
        Only data from the second day onwards is kept to ensure a full day of data for all sources. The function returns a DiaGame_data struct containing the processed data for CGM, meals, insulin, physical activity, mood, heart rate, accelerometer, and steps."""

        println("Loading data for patient: ", patient)
        main_filename = joinpath(DATA_PATH, "$(patient)")
        #Load CGM data
        cgm_data = DataFrame(CSV.File(joinpath(main_filename,"cgm.csv"), dateformat="yyyy-mm-dd HH:MM:SS"))
        T0 = DateTime(unique(Date.(cgm_data[!,:ts]))[2]) #Start from the start of second day
        idx_day2 = findfirst(Date.(cgm_data[!,:ts]) .== T0)
        cgm_data = cgm_data[idx_day2:end,:] #Only keep the second day onwards
        cgm_data[:,:t] = Dates.value.(round.(cgm_data[!,:ts] .- T0, Minute))

        #Load Meals data
        meals_data = DataFrame(CSV.File(joinpath(main_filename,"meals.csv"), dateformat="yyyy-mm-dd"))

        #Parse the date and time columns
        deleteat!(meals_data,findall(meals_data[!,:Date] .== "NaT"))
        meals_data[meals_data[!,:Date_Time] .== "NaT", :Date_Time] = meals_data[meals_data[!,:Date_Time] .== "NaT", :Date]
        meals_data[meals_data[!,:Time] .== "NaN", :Time] .= "00:00:00"

        #convert to DateTime types
        meals_data[!,:Date] = Date.(meals_data[!,:Date], "dd-uuu-YYYY")
        meals_data[!,:Date_Time] = DateTime.(meals_data[!,:Date_Time], "dd-uuu-YYYY HH:MM:SS")
        meals_data[!,:Time] = Time.(meals_data[!,:Time], "HH:MM:SS")

        idx_day2 = findfirst(Dates.value.((Date.(meals_data[!,:Date_Time]) .- Dates.Date(T0))).>=0)
        meals_data = meals_data[idx_day2:end,:] #Only keep the second day onwards
        meals_data[!,:t] = Dates.value.(round.(meals_data[!,:Date_Time] .- T0, Minute))

        #Accumulate the meal data into meal moments
        idx_known = (meals_data[!,:Time_Available] .== 1)
        meals_data_cleaned = combine(groupby(meals_data[idx_known,:],:Group_id), [:energy_kcal_ => sum => :calories, :carbohydrates_g_ => sum => :carbs, :fat_g_ => sum => :fat, :protein_g_ => sum => :protein, :fibre_g_ => sum => :fiber, :t => minimum => :t, :Date_Time => minimum => :ts, :period => minimum => :period, :Date => minimum => :Date])
        meals_data_cleaned[:,:carbs] = 1000*meals_data_cleaned[:,:carbs] #Convert to mg
        meals_data_cleaned[:,:fat] = 1000*meals_data_cleaned[:,:fat] #Convert to mg
        meals_data_cleaned[:,:protein] = 1000*meals_data_cleaned[:,:protein] #Convert to mg
        meals_data_cleaned[:,:fiber] = 1000*meals_data_cleaned[:,:fiber] #Convert to mg

        #Load Insulin data
        insulin_data = DataFrame(CSV.File(joinpath(main_filename,"insulin_log.csv"), dateformat="yyyy-mm-dd HH:MM:SS"))
        idx_day2 = findfirst(Dates.value.((Date.(insulin_data[!,:ts]) .- Dates.Date(T0))).>=0)
        if !isnothing(idx_day2)
            insulin_data = insulin_data[idx_day2:end,:] #Only keep the second day onwards
        else
            deleteat!(insulin_data, 1:nrow(insulin_data))
        end
        insulin_data[!,:t] = Dates.value.(round.(insulin_data[!,:ts] .- T0, Minute))
        insulin_data[!,:Date] = Date.(insulin_data[!,:ts])

        PA_data = DataFrame(CSV.File(joinpath(main_filename,"physical_activity.csv"), dateformat="dd-uuu-yyyy HH:MM:SS"))

        if nrow(PA_data)>0
            if typeof(PA_data[!,:Time][1]) <: AbstractString
                idx_notnan = (PA_data[!,:Time] .!= "NaN") .& (PA_data[!,:Date_Time] .!= "NaT")
            else
                idx_notnan = .!isnan.(PA_data[!,:Time])
            end

            Time_PA = Vector{Union{Time,Missing}}(undef, nrow(PA_data))
            Time_PA[idx_notnan] = Dates.Time.(PA_data[idx_notnan,:Time],"HH:MM:SS")
            Time_PA[Not(idx_notnan)] .= missing
            PA_data[!,:Time] = Time_PA

            if typeof(PA_data[!,:Date_Time]) != Vector{DateTime}
                Dates_Times = Vector{Union{DateTime,Missing}}(undef, nrow(PA_data))
                Dates_Times[idx_notnan] = DateTime.(PA_data[idx_notnan,:Date_Time], "dd-uuu-yyyy HH:MM:SS")
                Dates_Times[Not(idx_notnan)] .= missing
                PA_data[!,:Date_Time] = Dates_Times
            end

            time_PA = Vector{Union{Int64,Missing}}(undef, nrow(PA_data))
            time_PA[idx_notnan] .= Dates.value.(round.(PA_data[idx_notnan,:Date_Time] .- T0, Minute))
            time_PA[Not(idx_notnan)] .= missing
            PA_data[!,:t] = time_PA

            idx_day2 = findfirst(Dates.value.((Date.(PA_data[!,:Date]) .- Dates.Date(T0))).>=0)
            if !isnothing(idx_day2)
                PA_data = PA_data[idx_day2:end,:] #Only keep the second day onwards
            else
                deleteat!(PA_data, 1:nrow(PA_data))
            end
        else
            PA_data[!,:t] = Vector{Int64}(undef, 0)
        end

        mood_data = DataFrame(CSV.File(joinpath(main_filename,"mood_log.csv"), dateformat="yyyy-mm-dd HH:MM:SS"))
        idx_day2 = findfirst(Dates.value.((Date.(mood_data[!,:ts]) .- Dates.Date(T0))).>=0)
        mood_data = mood_data[idx_day2:end,:] #Only keep the second day onwards
        mood_data[!,:t] = Dates.value.(round.(mood_data[!,:ts] .- T0, Minute))
        mood_data[!,:Date] = Date.(mood_data[!,:ts])

        HR_data = DataFrame(CSV.File(joinpath(main_filename,"heart_rate.csv"), dateformat="yyyy-mm-dd HH:MM:SS"))
        idx_day2 = findfirst(Dates.value.((Date.(HR_data[!,:ts]) .- Dates.Date(T0))).>=0)
        HR_data = HR_data[idx_day2:end,:] #Only keep the second day onwards
        HR_data[!,:t] = Dates.value.(round.(HR_data[!,:ts] .- T0, Minute))
        HR_data[!,:Date] = Date.(HR_data[!,:ts])

        ACC_data = DataFrame(CSV.File(joinpath(main_filename,"accelerometer.csv"), dateformat="yyyy-mm-dd HH:MM:SS"))
        idx_day2 = findfirst(Dates.value.((Date.(ACC_data[!,:ts]) .- Dates.Date(T0))).>=0)
        ACC_data = ACC_data[idx_day2:end,:] #Only keep the second day onwards
        ACC_data[!,:t] = Dates.value.(round.(ACC_data[!,:ts] .- T0, Minute))

        steps_data = DataFrame(CSV.File(joinpath(main_filename,"pedometer.csv"), dateformat="yyyy-mm-dd HH:MM:SS"))
        idx_day2 = findfirst(Dates.value.((Date.(steps_data[!,:ts]) .- Dates.Date(T0))).>=0)
        steps_data = steps_data[idx_day2:end,:] #Only keep the second day onwards
        steps_data[!,:t] = Dates.value.(round.(steps_data[!,:ts] .- T0, Minute))
        steps_data[!,:Date] = Date.(steps_data[!,:ts])

        output = DiaGame_data(cgm_data, meals_data_cleaned, insulin_data, PA_data, mood_data, HR_data, ACC_data, steps_data)

        return output
    end

    struct DiaGame_data
        """ Struct to hold the DiaGame data for a patient, including CGM, meals, insulin, physical activity, mood, heart rate, accelerometer, and steps data. Each field is a DataFrame containing the respective data source."""

        CGM::DataFrame
        Meals::DataFrame
        Insulin::DataFrame
        PA::DataFrame
        Mood::DataFrame
        HR::DataFrame
        ACC::DataFrame
        Steps::DataFrame
    end

    function load_DiaGame_CGM_metrics(;per_day::Bool = true)
        """Loads the precomputed CGM metrics for the DiaGame dataset. If per_day is true, it loads the metrics for each day separately and concatenates them into a single DataFrame. 
        If per_day is false, it loads the total metrics for each patient from a single file. The function also handles parsing of missing values and returns a cleaned DataFrame with the CGM metrics."""

        main_folder = DATA_PATH
        if per_day
            data = DataFrame()
            patients = readdir(main_folder)
            patients = patients[length.(patients) .== 3]

            for pat in patients
                if !isfile(joinpath(main_folder, pat, "cgm_metrics.csv"))
                    continue
                end
                data_pat = DataFrame(CSV.File(joinpath(main_folder, pat, "cgm_metrics.csv")))
                data_pat[!,:ID] .= parse(Int64,pat)
                data = vcat(data,data_pat)
            end

        else
            data = DataFrame(CSV.File(joinpath(main_folder,"cgm_metrics_total.csv")))
        end

        for col in names(data)
            if all(ismissing.(data[!,col]))
                continue
            end
            if ("NaN" in data[!,col]) || ("NaT" in data[!,col]) || ("NA" in data[!,col])
                data[!,col] .= parse_with_nan(Float64, data[!,col])
            end
        end

        return data
    end

    function parse_with_nan(parse_type,array)
        """ Helper function to parse an array of values that may contain "NaN", "NaT", "BLOQ", or "NA" as missing values. The function takes a parse_type (e.g., Float64, DateTime) and an array of values, 
        and returns a new array where the specified strings are replaced with missing, and the other values are parsed to the given type."""

        parsed_array = Vector{Union{parse_type,Missing}}(undef, length(array))
        for (i, val) in enumerate(array)
            if val == "NaN" || val == "NaT" || val == "BLOQ" || val == "NA"
                parsed_array[i] = missing
            elseif typeof(val) <: parse_type
                parsed_array[i] = val
            else
                parsed_array[i] = parse(parse_type, val)
            end
        end
        return parsed_array
    end

    function add_features_DiaGame(metric_data)
        """ This function takes a DataFrame containing CGM metrics for the DiaGame dataset and adds additional features from the DiaGame demo and medication data. 
        It iterates through each patient in the metric_data, loads their corresponding demo and medication data, and computes various features such as BMI, age, diabetes duration, insulin resistance indices, medication usage, and more. 
        The function also computes features from the raw DiaGame data for each patient and merges them with the metric_data. Finally, it returns a full DataFrame with all the added features."""

        demo_data = load_DiaGame_demo()
        ID_labels = demo_data[!,:PatientNr]
        demo_data[!,:PatientNr] .= parse.(Int64, demo_data[!,:PatientNr])
        demo_data[demo_data[!,:Insulin] .== "BLOQ",:Insulin] .= 1.99/2.0
        demo_data[demo_data[!,:C_peptide] .== "BLOQ",:C_peptide] .= 0.03/2.0
        data_medication = load_DiaGame_medication()

        full_data = DataFrame()
        for pat in unique(metric_data[!,:ID])
            pat_data_demo = demo_data[demo_data[!,:PatientNr] .== pat,:]
            pat_data_medication = data_medication[data_medication[!,:ID] .== pat,:]
            idx_pat = (metric_data[!,:ID] .== pat)
            pat_metric_data = metric_data[idx_pat,:]
            if nrow(pat_metric_data) == 0
                continue
            end

            start_day = pat_data_demo[1,:Date_V1] + Dates.Day(1)
            end_day = pat_data_demo[1,:Date_V2] - Dates.Day(1)
            study_days = start_day:Dates.Day(1):end_day

            #delete if outside study days
            idx_outside = findall((pat_metric_data[!,:Date] .< start_day) .| (pat_metric_data[!,:Date] .> end_day))
            deleteat!(pat_metric_data, idx_outside)

            pat_metric_data[!,:BMI] .= pat_data_demo[1,:BMI]
            pat_metric_data[!,:BW] .= pat_data_demo[1,:Weight_kg]
            pat_metric_data[!,:Age] .= Dates.value(Dates.Year(start_day)) - pat_data_demo[1,:Year_Birth]
            pat_metric_data[!,:Duration_DM] .= Dates.value(Dates.Year(start_day) - Dates.Year(pat_data_demo[1,:DDmed_year_diagnosis]))
            pat_metric_data[!,:Sex] .= (!ismissing(pat_data_demo[1,:Demo_male]) ? "Male" : "Female")
            pat_metric_data[!,:HOMAIR] .= (pat_data_demo[1,:Glucose]*pat_data_demo[1,:Insulin])/22.5
            pat_metric_data[!,:HOMAB] .= (pat_data_demo[1,:Glucose]>3.5) ? (20*pat_data_demo[1,:Insulin])/(pat_data_demo[1,:Glucose] - 3.5) : 500.0
            pat_metric_data[!,:FG] .= pat_data_demo[1,:Glucose]
            pat_metric_data[!,:FI] .= pat_data_demo[1,:Insulin]
            pat_metric_data[!,:FC] .= pat_data_demo[1,:C_peptide]
            pat_metric_data[!,:HbA1c] .= pat_data_demo[1,:HbA1c]
            pat_metric_data[!,:TDID] .= !ismissing(pat_data_demo[1,"Daily_dose_U/kg/day"]) ? pat_data_demo[1,"Daily_dose_U/kg/day"] : 0.0
            pat_metric_data[!,:Type] .= (!ismissing(pat_data_demo[1,"DDmed_DM1"]) ? "DM1" : "DM2")
            pat_metric_data[!,:Insulin_Pump] .= (!ismissing(pat_data_demo[1,:Use_PumpTherapy]) ? 1 : 0)
            pat_metric_data[!,:HR] .= pat_data_demo[1,:HR_bpm]
            pat_metric_data[!,:BP_sys] .= parse(Int64,split(pat_data_demo[1,"BP_sys/dia"],"/")[1])
            pat_metric_data[!,:BP_dia] .= parse(Int64,split(pat_data_demo[1,"BP_sys/dia"],"/")[2])

            pat_metric_data[!,:GLP1] .= (any(pat_data_medication[!,"Generic Name"] .== "GLP-1 Agonist") ? 1 : 0)
            pat_metric_data[!,:SGLT2] .= (any(pat_data_medication[!,"Generic Name"] .== "SGLT2 Inhibitor") ? 1 : 0)
            pat_metric_data[!,:Metformin] .= (any(pat_data_medication[!,"Generic Name"] .== "Biguanides") ? 1 : 0)
            pat_metric_data[!,:SU] .= (any(pat_data_medication[!,"Generic Name"] .== "SU-derivaat") ? 1 : 0)

            DiaGame_data_pat = load_DiaGame_data(ID_labels[pat])
            if "Date" in names(pat_metric_data)
                df_features = DataFrame()
                for day in study_days
                    if day in pat_metric_data[!,:Date]
                        features_data = compute_features_DiaGame(DiaGame_data_pat, date = day)
                        features_data[!,:Date] .= day
                        df_features = vcat(df_features, features_data)
                    end
                end
                pat_metric_data = leftjoin(pat_metric_data, df_features, on = :Date, makeunique=true)

            else
                features_data = compute_features_DiaGame(DiaGame_data_pat)
                
                pat_metric_data = hcat(pat_metric_data, features_data)
            end
            
            #Replace insulin dose values with TDID if lower than TDID*BW*0.85 or higher than TDID*BW*1.5 or missing
            idx_low_dose = findall((pat_metric_data[!,:Insulin_Dose] .< pat_metric_data[1,:TDID]*pat_metric_data[1,:BW].*0.85) .| ismissing.(pat_metric_data[!,:Insulin_Dose]) .| (pat_metric_data[!,:Insulin_Dose] .> pat_metric_data[1,:TDID]*pat_metric_data[1,:BW].*1.5))
            pat_metric_data[idx_low_dose, :Insulin_Dose] .= pat_metric_data[idx_low_dose, :TDID].*pat_metric_data[idx_low_dose, :BW]

            #Replace long-acting insulin dose values with prescribed dose if lower than 50% of prescribed dose or higher than 150% of prescribed dose
            if any(contains.(pat_data_medication[!,"Generic Name"], "Long") .| contains.(pat_data_medication[!,"Generic Name"], "Intermediate"))
                prescribed_dose_long = pat_data_medication[findall(contains.(pat_data_medication[!,"Generic Name"], "Long") .| contains.(pat_data_medication[!,"Generic Name"], "Intermediate")), "Units"][1]
                idx_low_dose_long = findall((pat_metric_data[!,:Insulin_Dose_Long] .< prescribed_dose_long.*0.5) .| ismissing.(pat_metric_data[!,:Insulin_Dose_Long]) .| (pat_metric_data[!,:Insulin_Dose_Long] .> prescribed_dose_long.*1.5))
                pat_metric_data[idx_low_dose_long, :Insulin_Dose_Long] .= prescribed_dose_long

                pat_metric_data[!,:TDID_long] .= prescribed_dose_long
            else
                pat_metric_data[!,:TDID_long] .= 0.0
            end

            #Replace short-acting insulin dose values with prescribed dose if lower than 50% of prescribed dose or higher than 150% of prescribed dose
            if any(contains.(pat_data_medication[!,"Generic Name"], "Rapid")) && !any(.!ismissing.(pat_data_medication[!,"Pump Therapy"]))
                prescribed_dose_short = pat_data_medication[findall(contains.(pat_data_medication[!,"Generic Name"], "Rapid")), "Units"]
                prescribed_times_short = pat_data_medication[findall(contains.(pat_data_medication[!,"Generic Name"], "Rapid")), "Times per Day"]

                skip_short = false
                if (eltype(prescribed_dose_short[1])<:Char && contains(prescribed_dose_short[1], "needed")) || (eltype(prescribed_times_short[1])<:Char && contains(prescribed_times_short[1], "needed")) || (ismissing(prescribed_dose_short[1]) && ismissing(prescribed_times_short[1]))
                    skip_short = true
                end

                if eltype(prescribed_dose_short[1])<:Char
                    if length(prescribed_dose_short) > 1
                        total_dose_short = 0.0
                        for dose in prescribed_dose_short
                            if contains(dose, "-")
                                total_dose_short += mean(parse.(Float64, replace.(replace.(split(dose, "-"), " " => ""), "," => ".")))
                            else
                                total_dose_short += parse(Float64, replace(dose, " " => ""), "," => ".")
                            end
                        end
                        prescribed_dose_short = total_dose_short
                        prescribed_times_short = mean(prescribed_times_short)
                    else
                        prescribed_times_short = prescribed_times_short[1]
                        if contains(prescribed_dose_short[1], "-") && skip_short == false
                            prescribed_dose_short = mean(parse.(Float64, replace.(replace.(split(prescribed_dose_short[1], "-"), " " => ""), "," => ".")))
                        elseif skip_short == false
                            prescribed_dose_short = parse(Float64, replace(replace(prescribed_dose_short[1], " " => ""), "," => "."))
                        end
                    end
                elseif length(prescribed_dose_short) > 1 && eltype(prescribed_dose_short[1]) <: Number
                    prescribed_dose_short = mean(prescribed_dose_short)
                    prescribed_times_short = mean(prescribed_times_short)
                else
                    prescribed_dose_short = prescribed_dose_short[1]
                    prescribed_times_short = prescribed_times_short[1]
                end
                
                if skip_short == false
                    prescribed_dose_total = prescribed_dose_short*prescribed_times_short
                    idx_low_dose_short = findall((pat_metric_data[!,:Insulin_Dose_Short] .< prescribed_dose_total.*0.5) .| ismissing.(pat_metric_data[!,:Insulin_Dose_Short]) .| (pat_metric_data[!,:Insulin_Dose_Short] .> prescribed_dose_total.*1.5))
                    pat_metric_data[idx_low_dose_short, :Insulin_Dose_Short] .= prescribed_dose_total
                end

            elseif any(contains.(pat_data_medication[!,"Generic Name"], "Rapid")) && any(.!ismissing.(pat_data_medication[!,"Pump Therapy"]))
                prescribed_dose_short = pat_metric_data[1,:TDID]*pat_metric_data[1,:BW]
                idx_low_dose_short = findall((pat_metric_data[!,:Insulin_Dose_Short] .< prescribed_dose_short.*0.5) .| ismissing.(pat_metric_data[!,:Insulin_Dose_Short]) .| (pat_metric_data[!,:Insulin_Dose_Short] .> prescribed_dose_short.*1.5))
                pat_metric_data[idx_low_dose_short, :Insulin_Dose_Short] .= prescribed_dose_short
            end

            
            
            full_data = vcat(full_data, pat_metric_data)
        end

        return full_data
    end

    function compute_features_DiaGame(DiaGame_data_pat; date = nothing)
        """ This function computes various features from the raw DiaGame data for a given patient. It takes a DiaGame_data struct containing the patient's data and an optional date parameter. 
        If a date is provided, the function computes the features for that specific day; otherwise, it computes the average features across all available days. The computed features include average macronutrients per day, steps and their lags, 
        active minutes, resting heart rate, mood features, sleep duration, and insulin dosing features. The function returns a DataFrame with the computed features for the specified date or overall average."""

        #df = DataFrame(Carbs = Float64[], Fat = Float64[], Protein = Float64[])
        #Compute average macronutrients per day
        calories, carbs, fat, protein, fiber, carbs_energy, fat_energy, protein_energy = calculate_meal_features(DiaGame_data_pat)
        steps, steps_prior, steps_prior2 = calculate_steps_features(DiaGame_data_pat)
        active_minutes, resting_HR = calculate_activity_features(DiaGame_data_pat)
        Number_Negative, Number_Positive, Fraction_Negative = calculate_mood_features(DiaGame_data_pat)
        duration_sleep = calculate_sleep_features(DiaGame_data_pat)
        insulin_dose = calculate_insulin_dosing_features(DiaGame_data_pat)
        insulin_dose_long, insulin_dose_short, insulin_dose_short_meal = calculate_insulin_dosing_specifics_features(DiaGame_data_pat)

        df = DataFrame(:Calories => extract_feature_by_day(calories, date), 
                       :Carbs => extract_feature_by_day(carbs, date), 
                       :Fat => extract_feature_by_day(fat, date), 
                       :Protein => extract_feature_by_day(protein, date),
                       :Fiber => extract_feature_by_day(fiber, date),
                       :Carbs_Energy => extract_feature_by_day(carbs_energy, date),
                       :Fat_Energy => extract_feature_by_day(fat_energy, date),
                       :Protein_Energy => extract_feature_by_day(protein_energy, date),
                       :Steps => extract_feature_by_day(steps, date),
                       :Steps_prior => extract_feature_by_day(steps_prior, date),
                       :Steps_prior2 => extract_feature_by_day(steps_prior2, date),
                       :Active_minutes => extract_feature_by_day(active_minutes, date; default = 0.0),
                       :Resting_HR => extract_feature_by_day(resting_HR, date),
                       :Number_Negative => extract_feature_by_day(Number_Negative, date; default = 0.0),
                       :Number_Positive => extract_feature_by_day(Number_Positive, date; default = 0.0),
                       :Fraction_Negative => extract_feature_by_day(Fraction_Negative, date),
                       :Duration_Sleep => extract_feature_by_day(duration_sleep, date),
                       :Insulin_Dose => extract_feature_by_day(insulin_dose, date; default = 0.0),
                       :Insulin_Dose_Long => extract_feature_by_day(insulin_dose_long, date; default = 0.0),
                       :Insulin_Dose_Short => extract_feature_by_day(insulin_dose_short, date; default = 0.0),
                       :Insulin_Dose_Short_Meal => extract_feature_by_day(insulin_dose_short_meal, date; default = 0.0)
                       )
        return df
    end

    function calculate_meal_features(DiaGame_data_pat)
        """ This function calculates various features related to meals from the DiaGame data for a given patient. It computes the average calories, carbohydrates, fat, protein, 
        and fiber intake per day by grouping the meal data by date and summing the respective nutrients."""

        calories = combine(groupby(DiaGame_data_pat.Meals, :Date), :calories => sum => :mean_calories)
        carbs = combine(groupby(DiaGame_data_pat.Meals, :Date), :carbs => sum => :mean_carbs)
        fat = combine(groupby(DiaGame_data_pat.Meals, :Date), :fat => sum => :mean_fat)
        protein = combine(groupby(DiaGame_data_pat.Meals, :Date), :protein => sum => :mean_protein)
        fiber = combine(groupby(DiaGame_data_pat.Meals, :Date), :fiber => sum => :mean_fiber)
        carbs_energy = DataFrame([:Date => carbs[!, :Date], :carbs_energy => (carbs[!, :mean_carbs] .* 0.4) ./ calories[!, :mean_calories]])
        fat_energy = DataFrame([:Date => fat[!, :Date], :fat_energy => (fat[!, :mean_fat] .* 0.9) ./ calories[!, :mean_calories]])
        protein_energy = DataFrame([:Date => protein[!, :Date], :protein_energy => (protein[!, :mean_protein] .* 0.4) ./ calories[!, :mean_calories]])
        return calories, carbs, fat, protein, fiber, carbs_energy, fat_energy, protein_energy
    end

    function calculate_steps_features(DiaGame_data_pat)
        """ This function calculates features related to steps from the DiaGame data for a given patient. It computes the total number of steps taken each day. 
        It also computes the total steps for the prior day and two days prior by shifting the date accordingly."""

        DiaGame_data_pat.Steps[!,:diff] = [0; diff(DiaGame_data_pat.Steps[!,:steps])]
        DiaGame_data_pat.Steps[DiaGame_data_pat.Steps[!,:diff] .< 0, :diff] .= 0 #Set negative differences to zero
        steps = combine(groupby(DiaGame_data_pat.Steps, :Date), :diff => sum => :total_steps)
        deleteat!(steps, findall(steps[!,:total_steps] .== 0)) #Remove days with no steps
        steps_prior = copy(steps)
        steps_prior[!,:Date] .= steps_prior[!,:Date] .+ Dates.Day(1) #Shift the date by one day
        steps_prior2 = copy(steps)
        steps_prior2[!,:Date] .= steps_prior2[!,:Date] .+ Dates.Day(2) #Shift the date by two days
        return steps, steps_prior, steps_prior2
    end

    function calculate_activity_features(DiaGame_data_pat)
        """ This function calculates features related to physical activity from the DiaGame data for a given patient. It computes the total active minutes per day by summing the duration of physical activity sessions.
        It also computes the resting heart rate by taking the mean of the lowest 1-5 percentiles of heart rate values for each day, provided there are more than 100 heart rate measurements for that day. Non-positive heart rate values are removed before the calculation."""

        active_minutes = combine(groupby(DiaGame_data_pat.PA, :Date), :duration => sum => :active_minutes)

        HR_df = DiaGame_data_pat.HR
        deleteat!(HR_df, findall(HR_df[!,:value] .<= 0)) #Remove non-positive HR values

        min_quantiles = (x) -> length(x)>100 ? mean(quantile(x, [0.01, 0.02, 0.03, 0.04, 0.05])) : missing
        resting_HR = combine(groupby(HR_df, :Date), :value => min_quantiles => :resting_HR)

        return active_minutes, resting_HR
    end

    function calculate_mood_features(DiaGame_data_pat)
        """ This function calculates features related to mood from the DiaGame data for a given patient. It computes the number of negative mood reports (Sad, Angry, Stressed), 
        positive mood reports (Happy, Relaxed), and the fraction of negative mood reports out of the total mood reports for each day.
        To ensure that duplicate mood reports within a short time frame do not skew the results, the function first sorts the mood data by timestamp and removes any duplicate reports that occur within 
        1 minute of each other, keeping only the last report in such cases. The mood features are then calculated by grouping the cleaned mood data by date and applying the respective functions to count negative and positive moods and calculate the fraction of negative moods."""

        Moods = copy(DiaGame_data_pat.Mood)

        #Remove duplicate mood reports within 1 minute, keping the last report
        Moods = Moods[sortperm(Moods[!,:ts]),:] #Sort by timestamp
        Moods[!,:time_diff] = [diff(Moods[!,:ts]); Minute(32)] #Calculate time difference between reports
        idx_duplicates = findall(Moods[!,:time_diff] .<= Minute(1))
        deleteat!(Moods, idx_duplicates) #Remove duplicates

        num_neg = (x) -> length(x) > 0 ? sum(x .== "Sad" .|| x .== "Angry" .|| x .== "Stressed")/length(x) : missing #0.0
        num_pos = (x) -> length(x) > 0 ? sum(x .== "Happy" .|| x .== "Relaxed")/length(x) : missing #0.0
        frac_neg = (x) -> (num_neg(x)+num_pos(x))>0 ? (num_neg(x)/(num_neg(x)+num_pos(x))) : missing
        Number_Negative = combine(groupby(Moods, :Date), :value => num_neg => :Num_Negative)
        Number_Positive = combine(groupby(Moods, :Date), :value => num_pos => :Num_Positive)
        Fraction_Negative = combine(groupby(Moods, :Date), :value => frac_neg => :Fraction_Negative)

        return Number_Negative, Number_Positive, Fraction_Negative
    end

    function calculate_insulin_dosing_features(DiaGame_data_pat)
        insulin_dose = combine(groupby(DiaGame_data_pat.Insulin, :Date), :dose => sum => :total_dose)
        return insulin_dose
    end

    function calculate_insulin_dosing_specifics_features(DiaGame_data_pat)
        """ This function calculates specific features related to insulin dosing from the DiaGame data for a given patient. It computes the total insulin dose per day for long-acting and short-acting insulin separately.
        Additionally, it calculates the total short-acting insulin dose that was administered within 30 minutes before or after a meal. The function groups the insulin data by date and type to compute the total doses for long-acting and short-acting insulin, 
        and it identifies insulin doses that are close to meal times to calculate the short-acting insulin dose related to meals."""

        #Calculate total insulin dose per day and per type
        insulin_dose_long = combine(groupby(DiaGame_data_pat.Insulin[DiaGame_data_pat.Insulin[!,:type] .== "LongActing", :], [:Date]), :dose => sum => :total_dose_long)
        insulin_dose_short = combine(groupby(DiaGame_data_pat.Insulin[DiaGame_data_pat.Insulin[!,:type] .== "ShortActing", :], [:Date]), :dose => sum => :total_dose_short)
        idx_close_to_meal = [any(abs.(DiaGame_data_pat.Insulin[i,:ts] .- DiaGame_data_pat.Meals[:,:ts]) .<= Minute(30)) for i in 1:nrow(DiaGame_data_pat.Insulin)]
        insulin_dose_short_meal = combine(groupby(DiaGame_data_pat.Insulin[idx_close_to_meal,:], [:Date]), :dose => sum => :total_dose_short_meal)
        return insulin_dose_long, insulin_dose_short, insulin_dose_short_meal
    end

    function calculate_sleep_features(DiaGame_data_pat)
        """ This function calculates the duration of sleep for each day based on the heart rate data from the DiaGame dataset for a given patient. 
        It identifies periods of sleep by looking for increases in battery level, which indicate that the patient has gone to sleep, followed by decreases in battery level, which indicate that the patient has woken up. 
            The function computes the duration of each sleep period and sums them up to get the total minutes slept per day. The resulting DataFrame contains the date and the corresponding minutes slept for each day."""

        battery_level = DiaGame_data_pat.HR[!,:battery_level]
        idx_increases = findall(diff(battery_level) .> 0)
        df_sleep = DataFrame(Date = Date[], Duration = Float64[])
        for idx_increase in idx_increases
            idx_dip = findfirst(diff(battery_level[idx_increase:end]) .< 0)
            idx_drop = !isnothing(idx_dip) ? (idx_dip + idx_increase - 1) : continue
            time_slept = Dates.value.(round.(DiaGame_data_pat.HR[idx_drop,:ts] .- DiaGame_data_pat.HR[idx_increase,:ts], Minute))
            if !isnothing(time_slept) && time_slept > 0
                sleep_date = Date(DiaGame_data_pat.HR[idx_drop,:ts])
                df_sleep = vcat(df_sleep, DataFrame(Date = sleep_date, Duration = time_slept))
            end
        end

        Minutes_slept = combine(groupby(df_sleep, :Date), :Duration => sum => :Minutes_slept)

        return Minutes_slept
    end

    function extract_feature_by_day(df, date; default = missing)
        """ This function extracts a specific feature value from a DataFrame for a given date. If the date is not provided (i.e., it is nothing), the function returns the mean value of the feature across all days.
        If a date is provided, the function checks if that date exists in the DataFrame. If it does, it returns the feature value for that date; otherwise, it returns a default value (which can be specified as an argument, and defaults to missing)."""

        if isnothing(date)
            return mean(df[!,2])
        else
            if date in df[!,:Date]
                return df[df[!,:Date] .== date, 2][1]
            else
                return default
            end
        end 
    end

    function load_DiaGame_demo()
        """ This function loads the demographic data for the DiaGame dataset from an Excel file. It reads the data from the "Componenten" sheet of the specified Excel file and returns it as a DataFrame."""
        filename = joinpath(DATA_PATH, "DiaGame_demo.xlsx")
        df = DataFrame(XLSX.readtable(filename, "Componenten"))
        return df
    end

    function load_DiaGame_medication()
        """ This function loads the medication data for the DiaGame dataset from an Excel file. It reads the data from the "Sheet1" sheet of the specified Excel file and returns it as a DataFrame."""
        filename = joinpath(DATA_PATH, "Diagame_antidiabetic.xlsx")
        df = DataFrame(XLSX.readtable(filename, "Sheet1"))
        return df
    end


    function load_insulin_pump_data() 
        """ This function loads the insulin pump settings data for the DiaGame dataset from a CSV file."""
        return DataFrame(CSV.File(joinpath(DATA_PATH, "DiaGame_Pump_Settings.csv")))
    end   

end