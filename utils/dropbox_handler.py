import dropbox

class DropboxHandler:
    def __init__(self, config):
        self.enabled = config.dropbox_enabled
        if self.enabled:
            token =  open(f'./{config.dropbox_token_file}', 'r').read()
            self.dbx = dropbox.Dropbox(oauth2_access_token=token)
    
    def write(self, local_filename, filename):
        if self.enabled:
            file = open(local_filename,'rb').read()
            self.dbx.files_upload(file, f'/{filename}',mode=dropbox.files.WriteMode.overwrite)
        
    def read(self, filename):
        _, res = self.dbx.files_download(f'/{filename}')
        return res.content
