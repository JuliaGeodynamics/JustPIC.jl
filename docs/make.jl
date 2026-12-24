using Documenter, DocumenterVitepress, JustPIC

@info "Making documentation..."
makedocs(;
    sitename = "JustPIC.jl",
    authors = "Albert de Montserrat and contributors",
    modules = [JustPIC],
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/JuliaGeodynamics/JustPIC.jl",
        devbranch = "main",
        devurl = "dev",
    ),
    checkdocs = :exports,
    pages = [
        "Home" => "index.md",
        "Particles" => "particles.md",
        "Particle lifecycle" => "particle_lifecycle.md",
        "Grid layouts" => "grid_layouts.md",
        "Backends" => "backends.md",
        "CellArrays" => "CellArrays.md",
        "Interpolations" => [
            "interpolations.md",
            "vertex_interpolation.md",
            "centroid_interpolation.md",
            "pic_flip.md",
            "velocity_interpolation.md",
        ],
        "Particle fields" => "particle_fields.md",
        "Marker chain" => "marker_chain.md",
        "Marker surface" => "marker_surface.md",
        "Cubed-sphere shells" => "cubed_sphere.md",
        "Examples" => [
            "field_advection2D.md",
            "field_advection2D_MPI.md",
            "field_advection3D.md",
            "donut_advection_periodic.md",
            "temperature_flip.md",
        ],
        "I/O" => "IO.md",
        "Mixed GPU/CPU" => "mixed_CPU_GPU.md",
        "Input validation" => "validation.md",
        "Verification" => "verification.md",
        "Support matrix" => "support_matrix.md",
        "Public API" => "API.md",
        "Performance" => "performance.md",
        "Publications" => "publications.md",
    ],
)

DocumenterVitepress.deploydocs(;
    repo = "github.com/JuliaGeodynamics/JustPIC.jl",
    target = joinpath(@__DIR__, "build"),
    branch = "gh-pages",
    devbranch = "main",
    push_preview = true,
)
