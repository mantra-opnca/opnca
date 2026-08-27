document.addEventListener("DOMContentLoaded", function () {
  // Mobile sidebar toggle
  var toggle = document.getElementById("sidebar-toggle");
  var sidebar = document.getElementById("sidebar");

  if (toggle && sidebar) {
    toggle.addEventListener("click", function () {
      sidebar.classList.toggle("open");
    });

    document.addEventListener("click", function (e) {
      if (
        sidebar.classList.contains("open") &&
        !sidebar.contains(e.target) &&
        !toggle.contains(e.target)
      ) {
        sidebar.classList.remove("open");
      }
    });
  }

  // Client-side instant search index
  var searchIndex = [
    {
      title: "Overview & Introduction",
      url: "/",
      snippet: "Tensor-Native Operator Noncompartmental Analysis (TNO-NCA) introduction and core features."
    },
    {
      title: "1. Getting Started",
      url: "/guide/01_getting_started.html",
      snippet: "Installation, build requirements, CLI usage, and first 5-minute analysis."
    },
    {
      title: "2. Core Concepts & Architecture",
      url: "/guide/02_core_concepts.html",
      snippet: "TNO-NCA paradigm, tensor vs reference engines, execution plans, and axis layout."
    },
    {
      title: "3. Input Data Formats & Masks",
      url: "/guide/03_data_formats.html",
      snippet: "CSV column specifications, orthogonal observation-state masks (observed, BLQ, missing, excluded)."
    },
    {
      title: "4. Terminal Slope (λz) Selection",
      url: "/guide/04_terminal_slope.html",
      snippet: "Reverse centered-moment scans, PKNCA compatibility rules, adjusted R2 tolerance, opnca explain."
    },
    {
      title: "5. Exposure & Route Identifiability",
      url: "/guide/05_exposure_and_pk.html",
      snippet: "AUC/AUMC linear-up/log-down trapezoidal integration, partial intervals, IV vs extravascular clearance."
    },
    {
      title: "6. Steady State & Urinalysis",
      url: "/guide/06_steady_state_urine.html",
      snippet: "Multiple dosing, dosing interval tau, accumulation ratios, urinary amount and renal clearance."
    },
    {
      title: "7. BLQ & Missingness Handling",
      url: "/guide/07_blq_and_missing.html",
      snippet: "Conventional deterministic BLQ substitution, censored terminal likelihood, multiple imputation."
    },
    {
      title: "8. CLI Reference & Recipes",
      url: "/guide/08_cli_reference.html",
      snippet: "Command-line interface reference: calculate, explain, validate, benchmark, bundle, TOML configs."
    },
    {
      title: "9. R Package Guide",
      url: "/guide/09_r_package.html",
      snippet: "Using opnca from R, data.frame workflows, parameter constructors, and PKNCA parity checks."
    },
    {
      title: "10. Quality Flags & Diagnostics",
      url: "/guide/10_quality_flags.html",
      snippet: "Complete dictionary of QualityFlag and ResultStatus values, provenance metadata, reproducibility."
    },
    {
      title: "Tensor-Native Specification",
      url: "/opnca_tensor_native_specification.html",
      snippet: "Authoritative design and theoretical specification for opnca."
    },
    {
      title: "Associative PK Operators (APSO)",
      url: "/opnca_associative_pharmacokinetic_operators.html",
      snippet: "Companion research and algebra for associative merge operators."
    }
  ];

  var searchInput = document.getElementById("search-input");
  var searchResults = document.getElementById("search-results");

  if (searchInput && searchResults) {
    searchInput.addEventListener("input", function () {
      var query = this.value.trim().toLowerCase();
      if (!query) {
        searchResults.style.display = "none";
        searchResults.innerHTML = "";
        return;
      }

      var matches = searchIndex.filter(function (item) {
        return (
          item.title.toLowerCase().indexOf(query) !== -1 ||
          item.snippet.toLowerCase().indexOf(query) !== -1
        );
      });

      if (matches.length === 0) {
        searchResults.innerHTML = '<div class="search-result-item"><div class="search-result-snippet">No matching topics found.</div></div>';
      } else {
        searchResults.innerHTML = matches
          .map(function (item) {
            return (
              '<a href="' + item.url + '" class="search-result-item" style="display:block;text-decoration:none;">' +
              '<div class="search-result-title">' + item.title + '</div>' +
              '<div class="search-result-snippet">' + item.snippet + '</div>' +
              '</a>'
            );
          })
          .join("");
      }
      searchResults.style.display = "block";
    });

    document.addEventListener("click", function (e) {
      if (!searchInput.contains(e.target) && !searchResults.contains(e.target)) {
        searchResults.style.display = "none";
      }
    });
  }
});
