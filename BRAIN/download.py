import os
import urllib.request

def downloadCgosArchives():
    saveDirectory = "datasets_19x19/CGOS"
    os.makedirs(saveDirectory, exist_ok=True)
    
    for currentYear in range(2017, 2027):
        for currentMonth in range(1, 13):
            monthString = f"{currentMonth:02d}"
            
            downloadUrl = f"http://www.yss-aya.com/cgos/19x19/archives/19x19_{currentYear}_{monthString}.tar.bz2"
            savePath = f"{saveDirectory}/19x19_{currentYear}_{monthString}.tar.bz2"
            
            print(f"Downloading {currentYear}-{monthString}...")
            
            try:
                networkRequest = urllib.request.Request(
                    downloadUrl,
                    headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
                )
                
                with urllib.request.urlopen(networkRequest) as networkResponse:
                    with open(savePath, 'wb') as outputFile:
                        outputFile.write(networkResponse.read())
                print(f" -> Saved to {savePath}")
                
            except Exception as errorMessage:
                print(f" -> Failed: {errorMessage}")

if __name__ == "__main__":
    downloadCgosArchives()