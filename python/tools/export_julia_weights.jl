# Export a Flux Chain checkpoint (saved by training.jl / training_dqn.jl) to JSON
# so the Python port can load it with mec.checkpoint.load(net, "x.json").
#
# Usage (from Code/): julia --project=. ../python/tools/export_julia_weights.jl in.jld2 out.json
using JLD2, JSON

state = JLD2.load(ARGS[1], "model_state")
layers = map(state.layers) do l
	Dict("weight" => [collect(l.weight[i, :]) for i in 1:size(l.weight, 1)], "bias" => collect(l.bias))
end
open(ARGS[2], "w") do f
	JSON.print(f, Dict("layers" => layers))
end
