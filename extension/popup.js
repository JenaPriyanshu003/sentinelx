// Initialize toggle state from persistent storage
chrome.storage.local.get(['isScanningGlobal'], (result) => {
    document.getElementById('scan-toggle').checked = !!result.isScanningGlobal;
});

// Toggle the live scanning overlay globally across the browser
document.getElementById('scan-toggle').addEventListener('change', async (e) => {
    const isEnabled = e.target.checked;

    // Save to global storage
    chrome.storage.local.set({ isScanningGlobal: isEnabled });

    // Notify ALL tabs that are not system pages
    const tabs = await chrome.tabs.query({});
    const action = isEnabled ? "START_SCAN" : "STOP_SCAN";

    for (const tab of tabs) {
        if (!tab.url || tab.url.startsWith('chrome://') || tab.url.startsWith('edge://')) continue;

        chrome.tabs.sendMessage(tab.id, { action }, (response) => {
            if (chrome.runtime.lastError && isEnabled) {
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
});

// Open the bundled React dashboard as a new Chrome tab
document.getElementById('dashboard-btn').addEventListener('click', () => {
    const dashboardUrl = chrome.runtime.getURL('dashboard/index.html');
    chrome.tabs.create({ url: dashboardUrl });
});

// Force restart the extension to fix broken background workers
document.getElementById('reload-ext-btn').addEventListener('click', () => {
    chrome.runtime.reload();
});
