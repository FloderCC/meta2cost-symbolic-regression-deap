# Reemplazos realizados. Ojo: mantener salva de este archivo en notepad para cuando haga reemplazar que no se pierdan los cambios.

# cost_fixing_limited_ => '' // solo los nombres de archivos
# cost_fixing_limited_ => 'beam_grid_search' // solo en texto
# independent_ => ''
# exp2_ => 'exp_'

# pref_fixing_limited_ => ''


# cuando este tf 1ro hay que hacerlos en lo que se vaya a mezclar de tf. 2do actualizar los scripts para que trabajen con tt o tf y que salven en carpetas separadas. 3ro copiar los archivo a esas carpetas segun el target


import os

infix_to_replace = "pref_fixing_limited_"
replace_with = ''

root_directory_tree = "."

# Rename files and folders from bottom to top
for root, dirs, files in os.walk(root_directory_tree, topdown=False):

    # Rename files
    for file in files:
        if infix_to_replace in file:
            old_path = os.path.join(root, file)
            new_file_name = file.replace(infix_to_replace, replace_with)
            new_path = os.path.join(root, new_file_name)

            print(f"Renaming file: {old_path} -> {new_path}")

            # excluding the current file
            if file == "rename_utility.py":
                print(f"Skipped file because it is the script itself: {old_path}")
                continue

            if os.path.exists(new_path):
                print(f"Skipped file because target already exists: {new_path}")
                continue

            os.rename(old_path, new_path)

    # Rename folders
    for dir_name in dirs:
        if infix_to_replace in dir_name:
            old_path = os.path.join(root, dir_name)
            new_dir_name = dir_name.replace(infix_to_replace, replace_with)
            new_path = os.path.join(root, new_dir_name)

            print(f"Renaming folder: {old_path} -> {new_path}")

            if os.path.exists(new_path):
                print(f"Skipped folder because target already exists: {new_path}")
                continue

            os.rename(old_path, new_path)