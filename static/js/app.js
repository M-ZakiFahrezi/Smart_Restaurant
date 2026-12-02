let previousStatuses = {};
let statusHistory = [];

async function updateDashboard() {
  try {
    const response = await fetch("/api/status");

    if (!response.ok) {
      throw new Error("Gagal mengambil data API");
    }

    const data = await response.json();
    const tables = data.tables || [];

    // Status kamera
    setText(
      "camera-status",
      data.camera === "connected" ? "Kamera Terhubung" : "Kamera Terputus",
    );

    const indicator = document.getElementById("camera-indicator");
    if (indicator) {
      indicator.style.background =
        data.camera === "connected" ? "#22c55e" : "#ef4444";
    }

    // Statistik utama
    setText("total-meja", data.total_meja ?? tables.length);
    setText("meja-terisi", data.meja_terisi ?? 0);
    setText("meja-tersedia", data.meja_tersedia ?? 0);

    // Monitoring dan statistik
    renderTables(tables);
    renderStatistics(tables);

    // Riwayat aktivitas
    updateHistory(tables);
    renderHistory();
  } catch (error) {
    console.error("Dashboard Error:", error);
    setText("camera-status", "Koneksi Bermasalah");

    const indicator = document.getElementById("camera-indicator");
    if (indicator) {
      indicator.style.background = "#ef4444";
    }
  }
}

function setText(id, value) {
  const element = document.getElementById(id);
  if (element) element.textContent = value;
}

// Daftar monitoring meja
function renderTables(tables) {
  const container = document.getElementById("table-list");
  if (!container) return;

  const occupied = tables.filter((t) => t.status === "TERISI").length;
  const available = tables.filter((t) => t.status === "TERSEDIA").length;
  const observing = tables.filter(
    (t) => !["TERISI", "TERSEDIA"].includes(t.status),
  ).length;

  setText("summary-occupied", occupied);
  setText("summary-available", available);
  setText("summary-observing", observing);

  if (!tables.length) {
    container.innerHTML =
      '<p class="empty-state">Belum ada meja terdeteksi.</p>';
    return;
  }

  container.innerHTML = tables
    .map((table) => {
      let statusClass = "observing";

      if (table.status === "TERISI") {
        statusClass = "occupied";
      } else if (table.status === "TERSEDIA") {
        statusClass = "available";
      }

      return `
            <div class="table-item">
                <div class="table-info">
                    <strong>${escapeHTML(table.id)}</strong>
                    <small>Status meja</small>
                </div>
                <span class="status-badge ${statusClass}">
                    ${escapeHTML(table.status)}
                </span>
            </div>
        `;
    })
    .join("");
}

// Statistik okupansi
function renderStatistics(tables) {
  const occupied = tables.filter((t) => t.status === "TERISI").length;
  const available = tables.filter((t) => t.status === "TERSEDIA").length;
  const observing = tables.filter(
    (t) => !["TERISI", "TERSEDIA"].includes(t.status),
  ).length;

  const classified = occupied + available;
  const rate = classified ? Math.round((occupied / classified) * 100) : 0;

  setText("stat-total", tables.length);
  setText("stat-occupied", occupied);
  setText("stat-available", available);
  setText("stat-observing", observing);
  setText("stat-rate", classified ? rate + "%" : "—");

  const bar = document.getElementById("occupancy-bar");
  if (bar) bar.style.width = rate + "%";

  const condition = document.getElementById("restaurant-condition");

  if (condition) {
    if (!classified) {
      condition.textContent = "Menunggu data";
    } else if (rate >= 70) {
      condition.textContent = "Ramai";
    } else if (rate >= 35) {
      condition.textContent = "Cukup ramai";
    } else {
      condition.textContent = "Relatif sepi";
    }
  }
}

// Catat perubahan status meja
function updateHistory(tables) {
  const now = new Date();

  tables.forEach((table) => {
    const id = table.id;
    const status = table.status;
    const oldStatus = previousStatuses[id];

    if (oldStatus !== status) {
      statusHistory.unshift({
        id: id,
        oldStatus: oldStatus || "Belum diketahui",
        newStatus: status,
        time: now.toLocaleTimeString("id-ID"),
      });

      previousStatuses[id] = status;
    }
  });

  statusHistory = statusHistory.slice(0, 20);
}

// Tampilkan riwayat aktivitas
function renderHistory() {
  const container = document.getElementById("status-history");
  if (!container) return;

  if (!statusHistory.length) {
    container.innerHTML =
      '<p class="empty-state">Belum ada riwayat aktivitas.</p>';
    return;
  }

  container.innerHTML = statusHistory
    .map(
      (item) => `
        <div class="history-item">
            <div>
                <strong>${escapeHTML(item.id)}</strong>
                <small>
                    ${escapeHTML(item.oldStatus)}
                    → ${escapeHTML(item.newStatus)}
                </small>
            </div>
            <time>${escapeHTML(item.time)}</time>
        </div>
    `,
    )
    .join("");
}

// Pengamanan teks
function escapeHTML(value) {
  return String(value).replace(
    /[&<>"']/g,
    (char) =>
      ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;",
      })[char],
  );
}

// Jalankan dashboard
updateDashboard();
setInterval(updateDashboard, 1000);
