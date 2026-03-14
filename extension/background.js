// Minimal Background Service Worker
// SentinelX relies purely on content-script interactions injected from the popup
// to abide by Manifest V3 tight security standards and performance profiles.

chrome.runtime.onInstalled.addListener(() => {
    console.log("SentinelX Extension Installed Successfully.");
    
    // Create Context Menu for OSINT Click-to-Scan
    chrome.contextMenus.create({
        id: "scan_media",
        title: "Forensic Scan via SentinelX",
        contexts: ["all"]
    });
});

const API_ENDPOINT = "http://127.0.0.1:8000/predict/frame";
const API_BASE = "http://127.0.0.1:8000";

// Handle OSINT right-click scans
chrome.contextMenus.onClicked.addListener(async (info, tab) => {
    if (info.menuItemId === "scan_media") {
        const mediaUrl = info.srcUrl;
        
        // Show visual feedback on the extension icon
        chrome.action.setBadgeText({text: "SCAN"});
        chrome.action.setBadgeBackgroundColor({color: "#3b82f6"}); // Blue

        // Step 1: Instagram/TikTok anti-download overlay and Blob URL fallback!
        // If there's no explicit media URL, or it's a blob url (CORS blocked), trigger Live Scanner
        if (!mediaUrl || mediaUrl.startsWith('blob:')) {
            chrome.tabs.sendMessage(tab.id, { action: "CAPTURE_FOR_DASHBOARD" });
            setTimeout(() => chrome.action.setBadgeText({text: ""}), 1500);
            return;
        }

        const isVideo = info.mediaType === "video" || mediaUrl.match(/\.(mp4|webm|mkv|mov)$/i);

        try {
            // First download the media file as blob
            const res = await fetch(mediaUrl);
            if (!res.ok) throw new Error("Could not download media");
            const blob = await res.blob();
            
            // Send it directly to our FastAPI backed
            const formData = new FormData();
            formData.append('file', blob, isVideo ? 'media.mp4' : 'media.jpg');
            
            // Try to add user_email if authenticated
            try {
                const storageParams = await chrome.storage.local.get(['sentinelx_user_email']);
                if (storageParams.sentinelx_user_email) formData.append('user_email', storageParams.sentinelx_user_email);
            } catch (e) {}

            const endpoint = isVideo ? `${API_BASE}/predict/video` : `${API_BASE}/predict/image`;
            
            const uploadRes = await fetch(endpoint, {
                method: 'POST',
                body: formData
            });
            const data = await uploadRes.json();
            
            if (data.case_id) {
                // Done loading
                chrome.action.setBadgeText({text: "DONE"});
                chrome.action.setBadgeBackgroundColor({color: "#10b981"}); // Green
                
                // Open new tab in SentinelX Dashboard via deep link
                const dashboardUrl = chrome.runtime.getURL(`dashboard/index.html?case=${data.case_id}`);
                chrome.tabs.create({ url: dashboardUrl });
                
                setTimeout(() => chrome.action.setBadgeText({text: ""}), 3000);
            } else {
                throw new Error("No Case ID returned - " + data.detail);
            }
        } catch (error) {
            console.error("OSINT Scan error:", error);
            // Step 3: If direct download failed due to CORS or auth, fallback to the Live Shield
            chrome.tabs.sendMessage(tab.id, { action: "CAPTURE_FOR_DASHBOARD" });
            
            chrome.action.setBadgeText({text: "ERR"});
            chrome.action.setBadgeBackgroundColor({color: "#ef4444"}); // Red
            setTimeout(() => chrome.action.setBadgeText({text: ""}), 3000);
        }
    }
});

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    if (request.action === "ANALYZE_FRAME") {
        fetch(API_ENDPOINT, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ frame_base64: request.frame })
        })
            .then(response => {
                if (!response.ok) throw new Error("Backend returned " + response.status);
                return response.json();
            })
            .then(data => sendResponse({ result: data }))
            .catch(error => sendResponse({ error: error.message }));

        return true; // Keep message channel open for async response
    } else if (request.action === "GENERATE_REPORT") {
        // Content script grabbed a frame via canvas (Fallback Mode) and wants a Dashboard report!
        chrome.action.setBadgeText({text: "SCAN"});
        chrome.action.setBadgeBackgroundColor({color: "#3b82f6"}); // Blue
        
        // Convert Base64 frame to Blob
        fetch(request.frame)
            .then(res => res.blob())
            .then(async (blob) => {
                const formData = new FormData();
                formData.append('file', blob, 'frame.jpg');
                
                try {
                    const storageParams = await chrome.storage.local.get(['sentinelx_user_email']);
                    if (storageParams.sentinelx_user_email) formData.append('user_email', storageParams.sentinelx_user_email);
                } catch (e) {}

                const uploadRes = await fetch(`${API_BASE}/predict/image`, {
                    method: 'POST',
                    body: formData
                });
                const data = await uploadRes.json();
                
                if (data.case_id) {
                    chrome.action.setBadgeText({text: "DONE"});
                    chrome.action.setBadgeBackgroundColor({color: "#10b981"});
                    const dashboardUrl = chrome.runtime.getURL(`dashboard/index.html?case=${data.case_id}`);
                    chrome.tabs.create({ url: dashboardUrl });
                    setTimeout(() => chrome.action.setBadgeText({text: ""}), 3000);
                }
            })
            .catch(error => {
                console.error("OSINT Fallback error:", error);
                chrome.action.setBadgeText({text: "ERR"});
                chrome.action.setBadgeBackgroundColor({color: "#ef4444"});
                setTimeout(() => chrome.action.setBadgeText({text: ""}), 3000);
            });
            
        return true;
    }
});
