Issue: pysrc is a required dependency for the project, but it’s incompatible with Windows.

In PowerShell (run as an administrator), run “wsl --install”. After everything installs, you’ll be prompted to restart your computer to continue — restart your computer.

On restarting, you’ll be prompted with a WSL terminal installing Ubuntu. It’ll tell you to create a Unix username and password; your password won’t appear as it’s typed as a security precaution, but just type and enter.

Install VSCode if you haven’t already and install the WSL extension inside of it.

Run “code .” in the WSL terminal; if it’s working alright, you should see “WSL: Ubuntu” in the bottom-left corner. You should also be able to see your Windows files in the explorer tab.

Open a terminal in VSCode and create a Python virtual environment inside your Linux filesystem (assuming you cloned TJ-ADAPT-VQE under your name folder):

```sh
cd ~
mkdir projects
cd projects
python3 -m venv myenv
source myenv/bin/activate
pip install requests
```

```sh
python3 -m venv ~/venvs/tj-adapt-vqe
source ~/venvs/tj-adapt-vqe/bin/activate
```

```sh
cd /mnt/c/Users/{your name here}/TJ-ADAPT-VQE
```

Before you try running the experiments, run “pip install -r requirements.txt” — otherwise you’ll just keep getting errors and need to individually pip install things.

In order to run WSL again, just type “wsl” into PowerShell.
