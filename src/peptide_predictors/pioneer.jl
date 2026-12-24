# Offline bridge for the pinned wolski/Pioneer.jl project. No Koina calls.
using Arrow, DataFrames, JSON, Random
import Pioneer as P

"""Use Pioneer's seeded residue permutation once per stripped sequence."""
function shuffle_orders(stage)
    Random.seed!(1844)
    sequences = String.(Arrow.Table(joinpath(stage, "sequences.arrow")).sequence)
    key(s) = replace(s, 'I' => 'L')
    taken = Set(key.(sequences))
    shuffler = P.ShuffleSeq("", Vector{Char}(undef, 255), Vector{UInt8}(undef, 255),
                            Vector{UInt8}(undef, 255), 0x00, 0x00, Char[])
    accepted = String[]
    orders = Vector{UInt8}[]
    for seq in sequences
        for _ in 1:21
            candidate = P.shuffle_sequence!(shuffler, seq)
            key(candidate) in taken && continue
            order = shuffler.new_positions[1:length(seq)]
            String(collect(seq)[order]) == candidate || error("inconsistent shuffled residue map")
            push!(taken, key(candidate))
            push!(accepted, seq)
            push!(orders, order .- 0x01)
            break
        end
    end
    Arrow.write(joinpath(stage, "orders.arrow"), (;sequence=accepted, order=orders))
end

sulfurs(s) = UInt8(count(c -> c == 'M' || c == 'C', s))

function write_precursors(stage, dest)
    ions = DataFrame(Arrow.Table(joinpath(stage, "ions.arrow")))
    n = nrow(ions)
    for col in (:sequence, :accession_numbers, :proteome_identifiers)
        ions[!, col] = String.(ions[!, col])
    end
    ions.structural_mods = Vector{Union{Missing,String}}(ions.structural_mods)
    ions.start_idx = [UInt32.(collect(starts)) for starts in ions.start_idx]
    # Polars marks every Arrow field nullable. Pioneer's numeric getters require
    # concrete non-nullable primitive types, even when a column has no nulls.
    disallowmissing!(ions, Not(:structural_mods))
    ions.isotopic_mods = Vector{Union{Missing,String}}(missing, n)
    ions.length = UInt8.(length.(ions.sequence))
    ions.sulfur_count = sulfurs.(ions.sequence)
    ions.entrapment_group_id = zeros(UInt8, n)
    ions.num_enzymatic_termini = fill(UInt8(2), n)
    ions.base_target_id = copy(ions.pair_id)
    P.add_pair_indices!(ions)
    all(i -> !ismissing(i), ions.partner_precursor_idx) || error("incomplete pair")
    Arrow.write(joinpath(dest, "precursors_table.arrow"), ions)
    proteins = DataFrame(Arrow.Table(joinpath(stage, "proteins.arrow")))
    for name in names(proteins)
        proteins[!, name] = String.(proteins[!, name])
    end
    Arrow.write(joinpath(dest, "proteins_table.arrow"), proteins)
    return ions
end

fragment(::P.InstrumentAgnosticModel, t, i, args...) =
    P.CompactFrag(t.pid[i], t.mz[i], Float16(t.intensity[i]), args...)
fragment(::P.SplineCoefficientModel, t, i, args...) =
    P.SplineCompactFrag(t.pid[i], t.mz[i], NTuple{4,Float32}(Tuple(t.coefficients[i])), args...)

function build_indexes(t, ions, dest, model, fragments)
    starts = UInt64[1]
    n = nrow(ions)
    k = 1
    for pid in 1:n
        seq = ions.sequence[pid]
        rank = 0
        while k <= length(t.pid) && t.pid[k] == pid
            rank += 1
            y, pos = t.is_y[k], t.ordinal[k]
            residues = y ? last(seq, Int(pos)) : first(seq, Int(pos))
            sulfur = sulfurs(residues)
            sulfur <= 7 || error("fragment sulfur count exceeds Pioneer compact encoding")
            fragments[k] = fragment(model, t, k, y, !y, false, false, t.charge[k], pos,
                                    ions.prec_charge[pid], UInt8(rank), sulfur)
            k += 1
        end
        rank > 0 || error("precursor without fragments")
        push!(starts, UInt64(k))
    end
    k == length(t.pid) + 1 || error("invalid fragment IDs")
    bounds = P.FragBoundModel(P.ImmutablePolynomial((0f0,)), P.ImmutablePolynomial((10000f0,)))
    P.buildPionLib(dest, 0x04, 0x01, 0x03, 0x01, false, false, false, false, false,
                   false, 0x03, 0x1f, 1f0, 0f0, bounds, 0f0, 3f0, model;
                   detailed_frags=fragments, pid_to_fid=starts)
    return starts
end

"""Read both native index widths with the same loader SearchDIA calls."""
function verify_library(dest, ions, starts, fragments)
    params = P.parse_pioneer_parameters(P.asset_path("example_config", "defaultSearchParams.json"))
    entries = JSON.parsefile(joinpath(dest, "fragment_indices.json"))["indexes"]
    widths = [item["partition_width_da"] for item in entries]
    widths == collect(P.FRAGMENT_INDEX_WIDTHS) || error("missing Pioneer index width")
    sample = Float32[]
    for item in entries
        index = (main=String(item["main"]), presearch=String(item["presearch"]))
        lib = P.loadSpectralLibrary(dest, params; fragment_index=index)
        lookup = P.getFragmentLookupTable(lib)
        prec = P.getPrecursors(lib)
        length(prec) == nrow(ions) || error("precursor count changed")
        P.getMz(prec) == ions.mz || error("precursor m/z mismatch")
        P.getIrt(prec) == ions.irt || error("retention time mismatch")
        P.getCharge(prec) == ions.prec_charge || error("charge mismatch")
        all(isequal.(P.getStructuralMods(prec), ions.structural_mods)) || error("PTM mismatch")
        P.getIsDecoy(prec) == ions.is_decoy || error("decoy flag mismatch")
        lookup.prec_frag_ranges == starts || error("fragment range mismatch")
        P.getFragments(lookup) == fragments || error("fragment content changed after reload")
        if lookup isa P.SplineFragmentLookup
            first_peaks = view(P.getFragments(lookup), P.getPrecFragRange(lookup, 1))
            top = only(f for f in first_peaks if P.getRank(f) == 1)
            sample = [P.getIntensity(top, P.prepare_spline_fractions(x, P.getKnots(lookup)))
                      for x in (23f0, 30f0, 35f0)]
        end
        for i in 1:length(prec)
            r = P.getPrecFragRange(lookup, i)
            issorted(view(fragments, r), by=P.getMz) || error("fragment order mismatch")
        end
    end
    return widths, sample
end

function index_library(stage)
    dest = joinpath(stage, "output")
    ions = write_precursors(stage, dest)
    t = Arrow.Table(joinpath(stage, "fragments.arrow"))
    config = JSON.parsefile(joinpath(dest, "config.json"))
    name = String(config["predictors"]["ms2"])
    if hasproperty(t, :coefficients)
        knots = Float32.(collect(first(t.knots)))
        length(knots) == 8 && all(diff(knots) .> 0) || error("invalid knots")
        all(x -> Tuple(x) == Tuple(knots), t.knots) || error("Pioneer requires shared knots")
        P.serialize_to_jls(joinpath(dest, "spline_knots.jls"), knots)
        model = P.SplineCoefficientModel(name)
        fragments = Vector{P.SplineCompactFrag{4,Float32}}(undef, length(t.pid))
    else
        model = P.InstrumentAgnosticModel(name)
        fragments = Vector{P.CompactFrag{Float32}}(undef, length(t.pid))
    end
    starts = build_indexes(t, ions, dest, model, fragments)
    widths, sample = verify_library(dest, ions, starts, fragments)
    revision = joinpath(dirname(Base.active_project()), "REVISION")
    result = (; index_widths_da=widths, julia=string(VERSION), pioneer=string(pkgversion(P)),
                revision=isfile(revision) ? strip(read(revision, String)) : "local project",
                splines=hasproperty(t, :coefficients), sample_intensities=sample)
    write(joinpath(stage, "verified.json"), JSON.json(result))
end

if abspath(PROGRAM_FILE) == @__FILE__
    Dict("shuffle" => shuffle_orders, "index" => index_library)[ARGS[1]](ARGS[2])
end
