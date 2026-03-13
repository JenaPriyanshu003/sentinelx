// Initialize toggle states from persistent storage
chrome.storage.local.get(['isScanningGlobal', 'isScreenScanGlobal'], (result) => {
    document.getElementById('scan-toggle').checked = !!result.isScanningGlobal;
    document.getElementById('screen-scan-toggle').checked = !!result.isScreenScanGlobal;
});

// Toggle the live scanning overlay globally across the browser (Silent Hook Mode)
document.getElementById('scan-toggle').addEventListener('change', async (e) => {
    const isEnabled = e.target.checked;

    // Save to global storage and turn off screen scan
    chrome.storage.local.set({ isScanningGlobal: isEnabled, isScreenScanGlobal: false });
    document.getElementById('screen-scan-toggle').checked = false;

    broadcastAction(isEnabled ? "START_SCAN" : "STOP_SCAN");
});

// Toggle the Full Screen Mode (Screen Share Mode)
document.getElementById('screen-scan-toggle').addEventListener('change', async (e) => {
    const isEnabled = e.target.checked;

    // Save to global storage and turn off silent hook
    chrome.storage.local.set({ isScreenScanGlobal: isEnabled, isScanningGlobal: false });
    document.getElementById('scan-toggle').checked = false;

    broadcastAction(isEnabled ? "START_SCREEN_SCAN" : "STOP_SCAN");
});

async function broadcastAction(action) {
    const tabs = await chrome.tabs.query({});
    for (const tab of tabs) {
        if (!tab.url || tab.url.startsWith('chrome://') || tab.url.startsWith('edge://')) continue;

        chrome.tabs.sendMessage(tab.id, { action }, (response) => {
            if (chrome.runtime.lastError && (action === "START_SCAN" || action === "START_SCREEN_SCAN")) {
                // Not injected yet, inject if we are turning it ON
                chrome.scripting.insertCSS({
                    target: { tabId: tab.id },
                    files: ["content.css"]
                }).catch(() => { });

                chrome.scripting.executeScript({
                    target: { tabId: tab.id },
                    files: ["content.js"]
                }).then(() => {
                    setTimeout(() => {
                        chrome.tabs.sendMessage(tab.id, { action });
                    }, 100);
                }).catch(() => { });
            }
        });
    }
}

// Open the bundled React dashboard as a new Chrome tab
document.getElementById('dashboard-btn').addEventListener('click', () => {
    const dashboardUrl = chrome.runtime.getURL('dashboard/index.html');
    chrome.tabs.create({ url: dashboardUrl });
});

// Force restart the extension to fix broken background workers
document.getElementById('reload-ext-btn').addEventListener('click', () => {
    chrome.runtime.reload();
});
