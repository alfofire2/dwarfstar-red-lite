class Redlite < Formula
  desc "Native Metal runtime for Qwen3-Next-80B-A3B and Qwen4-35B-A3B on Apple Silicon Macs"
  homepage "https://github.com/alfofire2/dwarfstar-red-lite"
  url "https://github.com/alfofire2/dwarfstar-red-lite/releases/download/v0.11.0/redlite-0.11.0-macos-arm64.tar.gz"
  version "0.11.0"
  sha256 "95414bc7d11a575e9e93aad3d8598d061e0433648a4da824be589fbf75f7c696"
  license "MIT"

  depends_on arch: :arm64
  depends_on "hf"
  depends_on macos: :sonoma
  depends_on "python@3.13"

  def install
    bin.install Dir["bin/redlite-*"]
    libexec.install "python/redlite"
    libexec.install "python/integrations"   # the skill `redlite setup-claude-code` installs (read next to the package)
    (bin/"redlite").write <<~EOS
      #!/bin/sh
      PYTHONPATH="#{libexec}" exec "#{Formula["python@3.13"].opt_bin}/python3.13" -m redlite.cli "$@"
    EOS
  end

  def caveats
    <<~EOS
      Models go to ~/.redlite/models (set REDLITE_MODELS to change it):
        redlite download 24gb        # 19.3 GB, the Red Lite F2 file (48gb: IQ3_XXS for 48 GiB Macs)
        redlite download mtp         # 2.4 GB, the MTP head (faster decode, same output)
        redlite chat
      On a 24 GiB Mac, `redlite doctor` prints the GPU limit that keeps every expert resident.
      Qwen4-35B-A3B on Red Lite's own runtime (measured on a 48 GiB Mac only):
        redlite download qwen4-ista-iq3s && redlite download qwen4-table
        redlite serve --qwen4 ista-iq3s --native
      Without --native, --qwen4 runs llama.cpp at its own pin, not installed: build llama-server at the commit
      of the repository's scripts/bootstrap_qwen4.sh and set REDLITE_QWEN4_LLAMA_SERVER to it. A server
      `redlite delegate` starts is the native one with `redlite delegate --native --build ista-iq3s ...`
      (or REDLITE_DELEGATE_NATIVE=1). `redlite doctor` lists the Qwen4 pieces it finds.
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/redlite --version")
    assert_match "redlite-generate", shell_output("#{bin}/redlite-generate --help 2>&1")
    assert_match "redlite-qwen4-server", shell_output("#{bin}/redlite-qwen4-server --help 2>&1")
    assert_predicate libexec/"integrations/claude-code/redlite-worker/SKILL.md", :exist?
  end
end
