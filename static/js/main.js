/**
 * FlightDelay Predictor — Client Interaction, Form Validation & Chart.js Renderers
 */
(function () {
    "use strict";

    // -------------------------------------------------------------------------
    // 1. Mobile & Tablet Sidebar Drawer
    // -------------------------------------------------------------------------
    const sidebar = document.getElementById("appSidebar");
    const backdrop = document.getElementById("sidebarBackdrop");
    const toggleBtn = document.getElementById("sidebarToggleBtn");
    const closeBtn = document.getElementById("sidebarCloseBtn");

    function openSidebar() {
        if (!sidebar || !backdrop) return;
        sidebar.classList.add("open");
        backdrop.classList.add("show");
    }

    function closeSidebar() {
        if (!sidebar || !backdrop) return;
        sidebar.classList.remove("open");
        backdrop.classList.remove("show");
    }

    if (toggleBtn) toggleBtn.addEventListener("click", openSidebar);
    if (closeBtn) closeBtn.addEventListener("click", closeSidebar);
    if (backdrop) backdrop.addEventListener("click", closeSidebar);

    document.addEventListener("keydown", function (event) {
        if (event.key === "Escape") closeSidebar();
    });

    // -------------------------------------------------------------------------
    // 2. Validasi Klien & Loading State Formulir Prediksi (/predict)
    // -------------------------------------------------------------------------
    const predictForm = document.getElementById("predictionForm");
    if (predictForm) {
        const originEl = document.getElementById("origin_airport");
        const destEl = document.getElementById("destination_airport");
        const submitBtn = document.getElementById("submitPredictBtn");

        function validateAirports() {
            if (!originEl || !destEl) return true;
            if (originEl.value && destEl.value && originEl.value === destEl.value) {
                destEl.setCustomValidity("Bandara tujuan tidak boleh sama dengan bandara asal.");
                destEl.classList.add("is-invalid");
                return false;
            }
            destEl.setCustomValidity("");
            destEl.classList.remove("is-invalid");
            return true;
        }

        if (originEl) originEl.addEventListener("change", validateAirports);
        if (destEl) destEl.addEventListener("change", validateAirports);

        predictForm.addEventListener("submit", function (event) {
            const airportsOk = validateAirports();
            if (!predictForm.checkValidity() || !airportsOk) {
                event.preventDefault();
                event.stopPropagation();
                predictForm.classList.add("was-validated");
                return;
            }
            if (submitBtn && !submitBtn.disabled) {
                submitBtn.disabled = true;
                const label = submitBtn.querySelector(".btn-label");
                const spinner = submitBtn.querySelector(".btn-spinner");
                if (label) label.classList.add("d-none");
                if (spinner) spinner.classList.remove("d-none");
            }
        });
    }

    // -------------------------------------------------------------------------
    // Helper Pembaca JSON & Pembuat Grafik Chart.js
    // -------------------------------------------------------------------------
    function readPayload(elementId) {
        const el = document.getElementById(elementId);
        if (!el || typeof Chart === "undefined") return null;
        try {
            return JSON.parse(el.textContent || "{}");
        } catch (err) {
            console.error("Gagal mem-parsing JSON:", elementId, err);
            return null;
        }
    }

    function renderDoughnut(canvasId, summary) {
        const canvas = document.getElementById(canvasId);
        if (!canvas || !summary || !summary.total_flights) return;
        new Chart(canvas, {
            type: "doughnut",
            data: {
                labels: ["Tepat Waktu (< 15 menit)", "Terlambat (≥ 15 menit)"],
                datasets: [
                    {
                        data: [summary.on_time_flights || 0, summary.delayed_flights || 0],
                        backgroundColor: ["#10B981", "#F59E0B"],
                        borderColor: "#FFFFFF",
                        borderWidth: 3,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: "66%",
                plugins: {
                    legend: {
                        position: "bottom",
                        labels: { padding: 14, usePointStyle: true, font: { size: 12 } },
                    },
                },
            },
        });
    }

    function renderRateBar(canvasId, items, options) {
        const canvas = document.getElementById(canvasId);
        if (!canvas || !Array.isArray(items) || items.length === 0) return;
        const opts = options || {};
        const horizontal = Boolean(opts.horizontal);
        const labels = items.map((item) => item.label || item.code || item.name);
        const rates = items.map((item) => Number(((item.delay_rate || 0) * 100).toFixed(2)));

        new Chart(canvas, {
            type: "bar",
            data: {
                labels: labels,
                datasets: [
                    {
                        label: "Tingkat Keterlambatan (%)",
                        data: rates,
                        backgroundColor: opts.color || "#3285D5",
                        hoverBackgroundColor: "#1D3557",
                        borderRadius: 6,
                        maxBarThickness: horizontal ? 24 : 34,
                    },
                ],
            },
            options: {
                indexAxis: horizontal ? "y" : "x",
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => {
                                const val = horizontal ? ctx.parsed.x : ctx.parsed.y;
                                return `Tingkat Keterlambatan: ${val}%`;
                            },
                        },
                    },
                },
                scales: {
                    x: horizontal
                        ? { beginAtZero: true, ticks: { callback: (v) => `${v}%` }, grid: { color: "#E2E8F0" } }
                        : { grid: { display: false } },
                    y: horizontal
                        ? { grid: { display: false } }
                        : { beginAtZero: true, ticks: { callback: (v) => `${v}%` }, grid: { color: "#E2E8F0" } },
                },
            },
        });
    }

    // -------------------------------------------------------------------------
    // 3. Dashboard Charts (/)
    // -------------------------------------------------------------------------
    const dashPayload = readPayload("dashboard-chart-data");
    if (dashPayload && dashPayload.available) {
        renderDoughnut("dashboardDelayDistChart", dashPayload.summary);
        renderRateBar("dashboardMonthlyDelayChart", dashPayload.by_month, { color: "#3285D5" });
    }

    // -------------------------------------------------------------------------
    // 4. Flight Analytics Charts (/analytics)
    // -------------------------------------------------------------------------
    const analyticsPayload = readPayload("analytics-chart-data");
    if (analyticsPayload && analyticsPayload.available) {
        renderDoughnut("analyticsDistChart", analyticsPayload.summary);
        renderRateBar("analyticsMonthChart", analyticsPayload.by_month, { color: "#3285D5" });
        renderRateBar("analyticsDayChart", analyticsPayload.by_day, { color: "#1D3557" });
        renderRateBar("analyticsAirlineChart", analyticsPayload.by_airline, {
            horizontal: true,
            color: "#3285D5",
        });
        renderRateBar("analyticsAirportChart", analyticsPayload.top_origins, {
            horizontal: true,
            color: "#F59E0B",
        });

        // Grafik Garis: Keterlambatan per Jam Keberangkatan
        const hourCanvas = document.getElementById("analyticsHourChart");
        if (hourCanvas && Array.isArray(analyticsPayload.by_hour) && analyticsPayload.by_hour.length) {
            const labels = analyticsPayload.by_hour.map((item) => item.label);
            const rates = analyticsPayload.by_hour.map((item) =>
                Number(((item.delay_rate || 0) * 100).toFixed(2))
            );
            new Chart(hourCanvas, {
                type: "line",
                data: {
                    labels: labels,
                    datasets: [
                        {
                            label: "Persentase Terlambat (%)",
                            data: rates,
                            borderColor: "#3285D5",
                            backgroundColor: "rgba(50, 133, 213, 0.14)",
                            fill: true,
                            tension: 0.35,
                            pointRadius: 3,
                            pointBackgroundColor: "#1D3557",
                        },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            callbacks: { label: (ctx) => `Tingkat Keterlambatan: ${ctx.parsed.y}%` },
                        },
                    },
                    scales: {
                        y: { beginAtZero: true, ticks: { callback: (v) => `${v}%` }, grid: { color: "#E2E8F0" } },
                        x: { grid: { display: false } },
                    },
                },
            });
        }
    }

    // -------------------------------------------------------------------------
    // 5. Model Performance — Feature Importance Chart (/model-performance)
    // -------------------------------------------------------------------------
    const fiPayload = readPayload("fi-chart-data");
    if (fiPayload && fiPayload.available && Array.isArray(fiPayload.items)) {
        const fiCanvas = document.getElementById("featureImportanceChart");
        if (fiCanvas) {
            const labels = fiPayload.items.map((item) => item.label);
            const values = fiPayload.items.map((item) => Number((item.importance * 100).toFixed(2)));
            new Chart(fiCanvas, {
                type: "bar",
                data: {
                    labels: labels,
                    datasets: [
                        {
                            label: "Kontribusi (%)",
                            data: values,
                            backgroundColor: "#1D3557",
                            hoverBackgroundColor: "#3285D5",
                            borderRadius: 6,
                            maxBarThickness: 26,
                        },
                    ],
                },
                options: {
                    indexAxis: "y",
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            callbacks: { label: (ctx) => `Feature Importance: ${ctx.parsed.x}%` },
                        },
                    },
                    scales: {
                        x: { beginAtZero: true, ticks: { callback: (v) => `${v}%` }, grid: { color: "#E2E8F0" } },
                        y: { grid: { display: false } },
                    },
                },
            });
        }
    }
})();