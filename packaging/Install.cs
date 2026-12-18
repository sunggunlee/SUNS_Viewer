using System;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Windows.Forms;

class Install {
    const string Product = "SUNS Viewer";
    const string Version = "0.3.1";

    [STAThread]
    static int Main(string[] args) {
        bool extract = args.Length == 2 && args[0] == "--extract";
        try {
            string destination = extract ? Path.GetFullPath(args[1]) : Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "Programs", Product, Version);
            if (!extract && MessageBox.Show("Install " + Product + " " + Version +
                " for this account and add a Start menu shortcut?\n\n" + destination +
                "\n\nThe viewer includes a real example. New detection requires a separate SUNS environment.",
                Product, MessageBoxButtons.OKCancel, MessageBoxIcon.Information) != DialogResult.OK)
                return 0;
            if (Directory.Exists(destination))
                throw new IOException("This folder already exists. Your files were left in place.\n" + destination);
            var form = new Form { Text = "Installing SUNS Viewer", Width = 410, Height = 105,
                StartPosition = FormStartPosition.CenterScreen, ControlBox = false };
            var bar = new ProgressBar { Left = 20, Top = 18, Width = 350, Height = 22 };
            form.Controls.Add(bar);
            if (!extract) form.Show();
            Directory.CreateDirectory(destination);
            using (Stream input = Assembly.GetExecutingAssembly().GetManifestResourceStream("Viewer.zip"))
            using (var archive = new ZipArchive(input, ZipArchiveMode.Read)) {
                bar.Maximum = archive.Entries.Count;
                foreach(var item in archive.Entries) {
                    string path = Path.GetFullPath(Path.Combine(destination, item.FullName));
                    if (!path.StartsWith(destination + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                        throw new IOException("Invalid file path in package.");
                    Directory.CreateDirectory(Path.GetDirectoryName(path));
                    if (item.Name.Length != 0) item.ExtractToFile(path, false);
                    if (!extract) { bar.Value++; Application.DoEvents(); }
                }
            }
            form.Close();
            string exe = Path.Combine(destination, Product + ".exe");
            if (!File.Exists(exe)) throw new IOException("Incomplete viewer archive.");
            if (!extract) {
                var path = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), Product + ".lnk");
                dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
                dynamic shortcut = shell.CreateShortcut(path);
                if (File.Exists(path) && !String.Equals(shortcut.TargetPath, exe, StringComparison.OrdinalIgnoreCase)) {
                    path = Path.Combine(Path.GetDirectoryName(path), Product + " " + Version + ".lnk");
                    if (File.Exists(path)) throw new IOException("Existing shortcuts were preserved. Open " + exe);
                    shortcut = shell.CreateShortcut(path);
                }
                shortcut.TargetPath = exe;
                shortcut.WorkingDirectory = destination;
                shortcut.Save();
                MessageBox.Show("Open SUNS Viewer from the Start menu.\n\nInstalled in " + destination, Product);
            }
            return 0;
        } catch (Exception error) {
            if (!extract) MessageBox.Show(error.Message, Product, MessageBoxButtons.OK, MessageBoxIcon.Warning);
            else Console.Error.WriteLine(error);
            return 1;
        }
    }
}
