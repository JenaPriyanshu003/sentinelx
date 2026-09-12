// Minimal Background Service Worker
// SentinelX relies purely on content-script interactions injected from the popup
// to abide by Manifest V3 tight security standards and performance profiles.

chrome.runtime.onInstalled.addListener(() => {
    console.log("SentinelX Extension Installed Successfully.");
});

const DEFAULT_API = "http://127.0.0.1:8000/predict/frame";

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    if (request.action === "ANALYZE_FRAME") {
        chrome.storage.local.get(['apiEndpoint'], (res) => {
            const endpoint = res.apiEndpoint || DEFAULT_API;
            fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ frame_base64: request.frame })
            })
                .then(response => {
                    if (!response.ok) throw new Error("Neural Engine returned HTTP " + response.status);
                    return response.json();
                })
                .then(data => sendResponse({ result: data }))
                .catch(error => sendResponse({ error: error.message }));
        });

        return true; // Keep message channel open for async response
    }
});
