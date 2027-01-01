nn_mcp - video analysis on request (NN_Analysis, docs/10_video_analyst.md)

With the browser extension "Wisenet IP Installer" (wisenet-camera-discovery 1.5.23 or later):
put all files of this folder, without a folder around them, into

  Windows   %LOCALAPPDATA%\WisenetIPInstaller\nn-analysis\
  Linux     ~/.local/share/WisenetIPInstaller/nn-analysis/

and open the extension again. "Ask about the cameras" shows at the right.
The extension brings a detector for the pictures. Another YOLOX model in the
ONNX format takes its place when its .onnx file is put into the same folder.

With another MCP client: a server with the command

  nn_mcp --model requests.ckpt --chat tools.ckpt --detector yolox_nano.onnx

--chat adds the tool "ask": one question, answered in a sentence.

Windows needs the "Visual C++ Redistributable" of Microsoft (for onnxruntime.dll).

Licenses: nn_mcp, requests.ckpt and tools.ckpt GPL v3 (LICENSE), ONNX Runtime MIT
(onnxruntime-LICENSE.txt, onnxruntime-ThirdPartyNotices.txt).
Source: https://github.com/melchi45/nn_analysis
