using Documenter
using IntegratedPopulationModels

DocMeta.setdocmeta!(IntegratedPopulationModels, :DocTestSetup,
                   :(using IntegratedPopulationModels); recursive=true)

makedocs(;
    modules=[IntegratedPopulationModels],
    checkdocs=:none,
    sitename="IntegratedPopulationModels.jl",
    repo="https://github.com/EvoArt/IntegratedPopulationModels.jl/blob/{commit}{path}#{line}",
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://EvoArt.github.io/IntegratedPopulationModels.jl",
        repolink="https://github.com/EvoArt/IntegratedPopulationModels.jl",
    ),
    pages=["Home" => "index.md"],
)

deploydocs(; repo="github.com/EvoArt/IntegratedPopulationModels.jl")
